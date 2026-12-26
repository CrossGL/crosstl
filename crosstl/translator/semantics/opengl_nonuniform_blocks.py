"""Elements of block arrays that differ between invocations, for OpenGL.

``buffers[NonUniformResourceIndex(k)][i]`` reads the buffer of each invocation. An array of uniform or storage blocks
takes a dynamically uniform index in OpenGL (GLSL 4.60 section 4.3.9), so each such read moves to a function that goes
through the elements with a loop, whose index is uniform, and a statement that writes is repeated by one:

.. code-block:: glsl

    int cgl_element_index1 = int(k);               // buffers[NonUniformResourceIndex(k)][i] += 1;
    #ifdef VULKAN
        buffers[nonuniformEXT(cgl_element_index1)].data[i] += 1;
    #else
        for (int cgl_candidate1 = 0; cgl_candidate1 < 4; cgl_candidate1++) {
            if (cgl_candidate1 == cgl_element_index1) { buffers[cgl_candidate1].data[i] += 1; }
        }
    #endif

:mod:`.opengl_nonuniform_elements` does the same for textures and images. The loop over an array of structured buffers
that has no size ends at ``buffers.length()``. An element that is used as a whole keeps its marked index.
"""

from __future__ import annotations

from .. import ast as A
from .constant_buffers import constant_buffer_element
from .glsl_es_block_arrays import _MARK, BlockArrayIndexError, _BlockArrays, _literal
from .helpers import HELPER_MARK
from .hub_types import call_name, iter_functions
from .opengl_nonuniform_elements import NATIVE_INDEX, _is_marked, _uniform_indices
from .rewrite import clone

__all__ = ["select_nonuniform_blocks"]

_INDEX = "cgl_element_index"


class _MarkedBlockArrays(_BlockArrays):
    """The uses of a block array's element whose index is marked."""

    def __init__(self, program):
        super().__init__(program, "opengl")
        self.uniform = {
            id(node)
            for function in iter_functions(program)
            for node in _uniform_indices(function.body, frozenset())
        }

    def run(self, function, stage):
        if (function.annotations or {}).get(HELPER_MARK) != _MARK:
            super().run(function, stage)

    def element(self, access):
        if not isinstance(access, A.ArrayAccessNode) or not isinstance(
            access.array_expr, A.IdentifierNode
        ):
            return None
        index = access.index_expr
        if not _is_marked(index) or id(index) in self.uniform:
            return None
        if str(getattr(index.arguments[0], "name", None)).startswith(_INDEX):
            # A statement written here, which Vulkan runs with the index as it is.
            return None
        declared = self.scope.node_type(access.array_expr)
        size = getattr(getattr(declared, "size", None), "value", None)
        if size is None:
            size = getattr(declared, "size", None)
        if not isinstance(size, int) or isinstance(size, bool):
            # GLSL has unsized arrays of blocks in Vulkan programs only.
            held = getattr(declared, "element_type", None)
            if (
                access.array_expr.name in self.buffer_blocks
                or constant_buffer_element(held) is not None
            ):
                return None
        elif size < 2:
            return None
        return super().element(access)

    def unsized(self, array):
        return array

    def replace_read(self, node, field, key, child):
        try:
            super().replace_read(node, field, key, child)
        except BlockArrayIndexError:
            # The element keeps its marked index.
            return

    def repeated(self, statement, access):
        _array, size, _held, _storage = self.element(access)
        self.writes += 1
        index = self.unused(f"{_INDEX}{self.writes}")
        candidate = self.unused(f"cgl_candidate{self.writes}")
        declared = A.VariableNode(
            index, A.PrimitiveType("int"), self.integer(clone(access.index_expr))
        )
        mark = clone(access.index_expr)
        mark.arguments = mark.args = [A.IdentifierNode(index)]
        native = self.with_index(statement, access, mark)
        chosen = self.with_index(statement, access, A.IdentifierNode(candidate))
        return A.BlockNode(
            [declared, *_branches(index, [native], candidate, size, chosen)]
        )

    def unused(self, name):
        while name in self.locals:
            name += "_"
        return name

    @staticmethod
    def with_index(root, access, index):
        """A copy of ``root`` that has ``index`` in the place of the index of ``access``."""
        kept = access.index_expr
        access.index_expr = access.index = index
        copied = clone(root)
        access.index_expr = access.index = kept
        return copied

    def selection(self, size, read, first):
        mark = A.FunctionCallNode(
            A.IdentifierNode("nonuniformEXT"), [A.IdentifierNode("element")]
        )
        native = A.ReturnNode(self.with_index(read, first, mark))
        chosen = A.ReturnNode(
            self.with_index(read, first, A.IdentifierNode("candidate"))
        )
        # An index past the end reads element 0.
        return [
            *_branches("element", [native], "candidate", size, chosen),
            A.ReturnNode(read),
        ]


def _branches(index, native, candidate, size, chosen):
    """The statements for Vulkan under a condition that the generator writes as ``#ifdef``, and the loop after them."""

    def compared(left, operator, right):
        return A.BinaryOpNode(A.IdentifierNode(left), operator, right)

    return [
        A.IfNode(
            compared(index, "==", A.IdentifierNode(NATIVE_INDEX)), A.BlockNode(native)
        ),
        A.ForNode(
            A.VariableNode(candidate, A.PrimitiveType("int"), _literal(0)),
            compared(candidate, "<", _count(size)),
            A.UnaryOpNode("++", A.IdentifierNode(candidate), is_postfix=True),
            A.BlockNode(
                [
                    A.IfNode(
                        compared(candidate, "==", A.IdentifierNode(index)),
                        A.BlockNode([chosen]),
                    )
                ]
            ),
        ),
    ]


def _count(size):
    """The number of elements, ``size`` or the length of the array with this name."""
    if isinstance(size, int):
        return _literal(size)
    return A.FunctionCallNode(A.MemberAccessNode(A.IdentifierNode(size), "length"), [])


def _converted(node):
    """What the conversions to an integer in ``node`` convert."""
    while (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) in ("int", "uint")
        and len(node.arguments or []) == 1
    ):
        node = node.arguments[0]
    return node


def _mark_in_functions(program):
    """Mark an index where a function reads with a parameter that a call gives a marked value."""
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
    calls = [node for node in program.walk() if isinstance(node, A.FunctionCallNode)]
    done = set()
    while True:
        found = {
            (call_name(node), position): marked.function
            for node in calls
            if call_name(node) in functions
            for position, argument in enumerate(node.arguments or [])
            if _is_marked(marked := _converted(argument))
        }
        new = found.keys() - done
        if not new:
            return
        done |= new
        for name, position in new:
            for function in functions[name]:
                if position < len(function.parameters or []) and function.body:
                    parameter = function.parameters[position].name
                    _mark_uses(function.body, parameter, found[name, position])


def _mark_uses(body, name, mark):
    """Mark the indices and arguments in ``body`` that are the variable ``name``."""
    for node in list(body.walk()):
        if isinstance(node, A.ArrayAccessNode):
            if getattr(node.index_expr, "name", None) == name:
                node.index_expr = node.index = A.FunctionCallNode(
                    clone(mark), [node.index_expr]
                )
        elif isinstance(node, A.FunctionCallNode) and not _is_marked(node):
            node.arguments = node.args = [
                (
                    A.FunctionCallNode(clone(mark), [argument])
                    if getattr(argument, "name", None) == name
                    else argument
                )
                for argument in node.arguments or []
            ]


def select_nonuniform_blocks(program) -> None:
    """Go through the elements of a block array that is read or written with a marked index, for OpenGL."""
    if not isinstance(program, A.ShaderNode) or not any(
        _is_marked(node) for node in program.walk()
    ):
        return
    _mark_in_functions(program)
    walker = _MarkedBlockArrays(program)
    walker.run_program()
    program.functions[0:0] = walker.added.values()
