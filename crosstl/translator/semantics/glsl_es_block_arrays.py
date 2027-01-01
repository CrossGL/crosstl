"""Elements of a block array chosen at run time, for GLSL ES and WGSL, which index no such array at run time.

Every index into an array of uniform blocks or storage blocks is a constant expression in GLSL ES 3.00 and 3.10 (ESSL
3.10 section 4.3.9), and WGSL has no arrays of buffers: :mod:`wgsl_resource_arrays` declares a variable per element. Desktop GLSL, HLSL, SPIR-V and Metal choose the element at run time. :func:`select_block_array_elements`
moves such a read into a function that compares the index, and repeats a statement that writes for each element:

.. code-block:: glsl

    mat4 cgl_element_ubo(int element) {             // ubo[frame].view
        if (element == 1) { return ubo[1].view; }
        return ubo[0].view;
    }

    if (int(i) == 1) { b[1].total += n; }           // b[i].total += n;
    else { b[0].total += n; }

An index past the end selects element 0. A statement that uses the value of a write,
``x = atomicAdd(b[i].total, 1)``, is repeated as a whole. An array of uniform blocks without
a size gets one from :mod:`webgl_unsized_arrays`. Refused are an array of storage blocks without a size, a use of a whole block,
and such a write in the header of a loop or in a condition.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .constant_buffers import constant_buffer_element
from .helpers import HELPER_MARK
from .hub_types import call_name, element_type_node, iter_functions
from .non_uniform_indices import without_non_uniform_qualifier
from .rewrite import call, child_slot_list, clone, get_child, set_child
from .webgl_sampler_arrays import ConstantIndexWalker
from .webgl_unsized_arrays import size_uniform_block_arrays

__all__ = [
    "BlockArrayIndexError",
    "select_block_array_elements",
    "write_block_array_elements",
]

_TARGETS = frozenset({"webgl", "gles", "essl"})
_PREFIX = "cgl_element_"
_MARK = "glsl_es_block_arrays"
_BUFFERS = frozenset(
    "StructuredBuffer RWStructuredBuffer ByteAddressBuffer RWByteAddressBuffer".split()
)
_LOAD = "buffer_load"
# The words that each load of a byte address buffer gives.
_LOADS = {_LOAD: 1, "buffer_load2": 2, "buffer_load3": 3, "buffer_load4": 4}
_DIMENSIONS = "buffer_dimensions"
# Calls that write to a buffer they are given, by the start of their names, and the ones with an output after the first.
_WRITING_CALLS = ("atomic", "interlocked", "buffer_", "imageatomic")
_OUTPUT_CALLS = frozenset(
    "modf frexp uaddCarry usubBorrow umulExtended imulExtended".split()
)
_ES_LIMIT = "GLSL ES indexes a block array with constant expressions only"
_LIMITS = {"wgsl": "WGSL has no arrays of buffers"}
_INT = A.PrimitiveType("int")
_UINT = A.PrimitiveType("uint")


class BlockArrayIndexError(TranslationDiagnostic):
    """A use of a run-time element of a block array that GLSL ES cannot express."""

    code = f"{CODE_PREFIX}opengl-es-block-array-index-unsupported"
    missing_capabilities = ("opengl.es.dynamic-block-array-index",)


def select_block_array_elements(program, target) -> None:
    """Give every index into a block array of ``program`` a constant value, for the GLSL ES targets."""
    if str(target or "").lower() in _TARGETS:
        size_uniform_block_arrays(program)
        write_block_array_elements(program, target)


def write_block_array_elements(program, target) -> None:
    """Move each use of a run-time element of a block array to functions and statements with constant indices."""
    if not isinstance(program, A.ShaderNode):
        return
    walker = _BlockArrays(program, str(target).lower())
    walker.run_program()
    program.functions[0:0] = walker.added.values()


def _literal(value):
    return A.LiteralNode(value, _INT)


def _is_read(node):
    """Whether ``node`` loads from a buffer, or asks for the number of its elements alone."""
    if not isinstance(node, A.FunctionCallNode):
        return False
    count = len(node.arguments or [])
    name = call_name(node)
    return (name in _LOADS and count == 2) or (name, count) == (_DIMENSIONS, 1)


def _loaded_type(access, buffer_type):
    """The type of an element of ``buffer_type`` that ``access`` reads: words, for a byte address buffer."""
    if "ByteAddressBuffer" not in str(getattr(buffer_type, "name", None)):
        return element_type_node(buffer_type)
    words = _LOADS.get(call_name(access)) if _is_read(access) else None
    return A.VectorType(clone(_UINT), words) if (words or 0) > 1 else words and _UINT


def _is_length(node):
    """Whether ``node`` is ``array.length()``."""
    return (
        isinstance(node, A.FunctionCallNode)
        and isinstance(node.function, A.MemberAccessNode)
        and node.function.member == "length"
        and not node.arguments
    )


def _holds_statement(node, child):
    """Whether ``child`` is a statement of ``node``, not one of its values: a loop's header takes no block."""
    if isinstance(node, A.ExpressionStatementNode) or (
        isinstance(node, A.ForNode) and child is not node.body
    ):
        return False
    return isinstance(node, A.BlockNode) or not isinstance(child, A.ExpressionNode)


def _names(node):
    return {str(name).lower() for name in getattr(node, "qualifiers", None) or []}


def _is_buffer_block(node):
    return any(
        str(attribute.name).lower() == "glsl_buffer_block"
        for attribute in getattr(node, "attributes", None) or []
    )


class _BlockArrays(ConstantIndexWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.added = {}
        self.taken = {str(function.name) for function in iter_functions(program)}
        self.writes = 0
        self.parameters = {}
        self.locals = set()
        for function in iter_functions(program):
            self.parameters.setdefault(function.name, []).append(
                function.parameters or []
            )
            if function.body is not None:
                self.locals |= {
                    node.name
                    for node in function.body.walk()
                    if isinstance(node, A.VariableNode)
                }
        # Arrays of buffer blocks, whose element type is the block's structure without a mark of its own.
        self.buffer_blocks = {
            variable.name
            for variable in getattr(program, "global_variables", None) or []
            if _is_buffer_block(variable)
        }

    # What an access reads --------------------------------------------------------------------------------------
    def element(self, access):
        """``(array, size, element type, is storage)`` when ``access`` is a run-time element of a block array."""
        if not isinstance(access, A.ArrayAccessNode) or not isinstance(
            access.array_expr, A.IdentifierNode
        ):
            return None
        array = access.array_expr.name
        declared = self.scope.node_type(access.array_expr)
        if not isinstance(declared, A.ArrayType):
            return None
        held = declared.element_type
        uniform = constant_buffer_element(held)
        storage = array in self.buffer_blocks or (
            getattr(held, "name", None) in _BUFFERS
        )
        if uniform is None and not storage:
            return None
        size = getattr(declared.size, "value", declared.size)
        if not isinstance(size, int) or isinstance(size, bool):
            if storage and self.target in _TARGETS:
                self.refuse_unsized_storage(array)
            size = self.unsized(array)
        if self.is_constant_index(access.index_expr):
            return None
        return array, size, uniform or held, storage

    def refuse_unsized_storage(self, array):
        """A constant index alone cannot make a runtime descriptor array available on these targets."""
        if any(isinstance(node, A.RayQueryOpNode) for node in self.program.walk()):
            target = "GLSL ES 3.10" if self.target == "gles" else "WebGL 2"
            advice = (
                f"{target} also lacks ray queries. Use Vulkan to keep both the descriptor array and "
                "the ray queries, or supply the hit data and geometry in textures."
            )
        elif self.target == "gles":
            advice = "Give the block array an explicit size or use Vulkan for runtime descriptor arrays."
        else:
            advice = (
                "WebGL 2 has no storage blocks. For reads, combine the data in one read-only buffer "
                "with offsets so it can become a texture, or use Vulkan."
            )
        raise BlockArrayIndexError(
            f"'{array}' is an array of storage blocks without a size. {advice}",
            target=self.target,
        )

    def unsized(self, array):
        """The number of elements of the ``array`` that the program declares without one."""
        self.refuse(array, "is an array of blocks without a size")

    def base(self, expr):
        """The nodes from the innermost access in ``expr``, a run-time element of a block array, out to ``expr``."""
        chain = [expr]
        while True:
            node = chain[0]
            if self.element(node) is not None:
                return chain
            if isinstance(node, A.MemberAccessNode):
                chain.insert(0, node.object_expr)
            elif isinstance(node, A.ArrayAccessNode):
                chain.insert(0, node.array_expr)
            elif _is_read(node):
                chain.insert(0, node.arguments[0])
            elif _is_length(node):
                chain.insert(0, node.function.object_expr)
            else:
                return None

    def integer(self, expr):
        expr = without_non_uniform_qualifier(expr)
        kind = self.scope.infer(expr)
        if kind is not None and (kind.kind, kind.lanes, kind.bits) == ("i", 1, 32):
            return expr
        return call("int", [expr])

    def refuse(self, array, reason):
        raise BlockArrayIndexError(
            f"'{array}' {reason}; {_LIMITS.get(self.target, _ES_LIMIT)}",
            target=self.target,
        )

    # The walk --------------------------------------------------------------------------------------------------
    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            self.note_constant(node)
        if isinstance(node, A.ASTNode) and not isinstance(
            node, (A.FunctionNode, A.StructNode)
        ):
            if isinstance(node, A.BlockNode):
                node.statements = self.split_declarations(node.statements)
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                written = self.written(child) if _holds_statement(node, child) else None
                if written is not None:
                    set_child(node, field, key, self.repeated(child, written))
                elif isinstance(child, A.ExpressionNode):
                    self.replace_read(node, field, key, child)
        super()._walk(node)

    def written(self, statement):
        """The run-time element of a storage block array that ``statement`` writes, or ``None``."""
        if isinstance(statement, A.ReturnNode):
            return self.written_within(statement)
        if isinstance(statement, A.ExpressionStatementNode):
            statement = statement.expression
        place = self.written_place(statement)
        if place is None and isinstance(
            statement, (A.ExpressionNode, A.AssignmentNode)
        ):
            place = self.written_within(statement)
        return place

    def written_within(self, statement):
        """The element that a part of ``statement`` writes, unless a condition decides whether it is evaluated."""
        parts = [part for part in statement.walk() if part is not statement]
        if any(
            isinstance(part, A.TernaryOpNode)
            or (isinstance(part, A.BinaryOpNode) and part.op in ("&&", "||"))
            for part in [statement, *parts]
        ):
            return None
        places = (self.written_place(part) for part in parts)
        return next((place for place in places if place is not None), None)

    def split_declarations(self, statements):
        """``statements`` with each declaration whose initial value writes to a chosen element as an assignment."""
        split = []
        for statement in statements:
            split.append(statement)
            value = getattr(statement, "initial_value", None)
            if (
                isinstance(statement, A.VariableNode)
                and isinstance(value, A.ExpressionNode)
                and statement.var_type is not None
                and not _names(statement) & {"const", "constant"}
                and (self.written_place(value) or self.written_within(value))
            ):
                statement.initial_value = None
                split.append(
                    A.ExpressionStatementNode(
                        A.AssignmentNode(A.IdentifierNode(statement.name), value)
                    )
                )
        return split

    def written_place(self, statement):
        """The run-time element of a storage block array that the expression ``statement`` writes itself."""
        if isinstance(statement, A.AssignmentNode):
            places = [statement.target]
        elif isinstance(statement, A.UnaryOpNode):
            places = [statement.operand]
        elif isinstance(statement, A.FunctionCallNode):
            places = list(statement.arguments or [])
        else:
            return None
        for place in places:
            chain = self.base(place)
            if (
                chain is not None
                and self.element(chain[0])[3]
                and self.may_write(statement, place)
            ):
                return chain[0]
        return None

    def may_write(self, node, place):
        """Whether ``node`` writes to its operand ``place``."""
        if isinstance(node, A.AssignmentNode):
            return place is node.target
        if isinstance(node, A.UnaryOpNode):
            return node.op in ("++", "--", "post++", "post--", "&")
        if not isinstance(node, A.FunctionCallNode):
            return False
        name = call_name(node)
        position = next(
            (i for i, argument in enumerate(node.arguments or []) if argument is place),
            None,
        )
        if position is None:
            return False
        if name in self.parameters:
            return any(
                position < len(parameters)
                and _names(parameters[position]) & {"out", "inout"}
                for parameters in self.parameters[name]
            )
        if _is_read(node):
            return False
        return name.lower().startswith(_WRITING_CALLS) or (
            position > 0 and name in _OUTPUT_CALLS
        )

    def repeated(self, statement, access):
        """``statement``, which writes to the run-time block array element ``access``, once for each element."""
        array, size, _held, _storage = self.element(access)
        self.writes += 1
        index = f"cgl_element_index{self.writes}"
        while index in self.locals:
            index += "_"
        declared = A.VariableNode(
            index, clone(_INT), self.integer(clone(access.index_expr))
        )
        branch = A.BlockNode([self.with_element(statement, access, 0)])
        for element in range(size - 1, 0, -1):
            branch = A.IfNode(
                A.BinaryOpNode(A.IdentifierNode(index), "==", _literal(element)),
                A.BlockNode([self.with_element(statement, access, element)]),
                branch,
            )
        return A.BlockNode([declared, branch])

    @staticmethod
    def with_element(root, access, element):
        """A copy of ``root`` that has element ``element`` of the array in the place of ``access``."""
        index = access.index_expr
        access.index_expr = access.index = _literal(element)
        copied = clone(root)
        access.index_expr = access.index = index
        return copied

    def replace_read(self, node, field, key, child):
        chain = self.base(child)
        if chain is None:
            return
        array, size, kind, storage = self.element(chain[0])
        if storage and self.may_write(node, child):
            self.refuse(
                array, "has an element that is chosen at run time written there"
            )
        parameters, passed, last = [], [], None
        read = first = A.ArrayAccessNode(A.IdentifierNode(array), _literal(0))
        for outer in chain[1:]:
            counted = None
            if _is_length(outer):
                following, index = _INT, None
                counted = A.FunctionCallNode(A.MemberAccessNode(read, "length"), [])
            elif _is_read(outer) and len(outer.arguments) == 1:
                following, index = _UINT, None
                counted = call("uint", [call(_DIMENSIONS, [read])])
            elif isinstance(outer, A.MemberAccessNode):
                members = self.scope.structs.get(getattr(kind, "name", None)) or {}
                following, index = members.get(outer.member), None
            else:
                following = _loaded_type(outer, kind)
                index = (
                    outer.arguments[1]
                    if isinstance(outer, A.FunctionCallNode)
                    else outer.index_expr
                )
            if following is None:
                # A swizzle, a column or a component, which the value the function returns has as well.
                break
            if counted is not None:
                read = counted
            elif index is None:
                read = A.MemberAccessNode(read, outer.member)
            else:
                name = f"index{len(parameters)}"
                parameters.append(A.ParameterNode(name, clone(_INT)))
                passed.append(self.integer(index))
                read = (
                    call(call_name(outer), [read, A.IdentifierNode(name)])
                    if isinstance(outer, A.FunctionCallNode)
                    else A.ArrayAccessNode(read, A.IdentifierNode(name))
                )
            kind, last = following, outer
        if last is None and storage:
            # A buffer passed to a function, which the generator writes out or refuses.
            return
        if last is None or (isinstance(kind, A.ArrayType) and kind.size is None):
            self.refuse(
                array, "has an element that is chosen at run time used as a whole"
            )
        selected = call(
            self.helper(array, size, kind, parameters, read, first),
            [self.integer(chain[0].index_expr), *passed],
        )
        if last is child:
            set_child(node, field, key, selected)
            return
        outer = chain[chain.index(last) + 1]
        slot = next(s for s in child_slot_list(outer) if get_child(outer, *s) is last)
        set_child(outer, *slot, selected)

    def helper(self, array, size, kind, parameters, read, first):
        """The name of the function that gives ``read``, made of ``first``, for each element of ``array``."""
        shape = str(read)
        if (array, shape) in self.added:
            return self.added[(array, shape)].name
        name, count = f"{_PREFIX}{array}", 1
        while name in self.taken:
            count += 1
            name = f"{_PREFIX}{array}_{count}"
        self.taken.add(name)
        function = A.FunctionNode(
            name,
            clone(kind),
            [A.ParameterNode("element", clone(_INT)), *parameters],
            A.BlockNode(self.selection(size, read, first)),
        )
        function.annotations[HELPER_MARK] = _MARK
        self.added[(array, shape)] = function
        return name

    def selection(self, size, read, first):
        """The body of the function that gives ``read``, made of ``first``, for its parameter ``element``."""
        statements = [
            A.IfNode(
                A.BinaryOpNode(A.IdentifierNode("element"), "==", _literal(element)),
                A.BlockNode([A.ReturnNode(self.with_element(read, first, element))]),
            )
            for element in range(1, size)
        ]
        # An index past the end reads element 0 as well.
        return [*statements, A.ReturnNode(read)]
