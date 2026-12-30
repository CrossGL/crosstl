"""Loops over the elements of an array, written as loops over its indices.

``for e in a { ... }`` binds each element of the array ``a`` in turn; a Metal ``for (float e : a)`` reads as
``for e: float in a``. CrossGL also has ``for i in n``, which counts to an integer. Generators that know only that
form compared the counter with the array (``for (int e = 0; e < a; ++e)``), which no compiler accepts. For them the
loop becomes ::

    for (int e_index = 0; e_index < 3; e_index++) { float e = a[e_index]; ... }

Three rules of a range-based ``for`` (C++17 [stmt.ranged]) hold in that form too. The array expression is evaluated
once: an index in it that is not a literal goes into a local before the loop. The array itself is not copied, so an
element that the body changes is read changed. A binding declared as a reference is another name of the element, so
the body uses the element in its place; a constant reference of another type binds a converted copy.

Metal has such a loop, but not over an array parameter, which is a pointer in C++, so only those loops change there.
The HLSL and GLSL generators write the index loop themselves. WGSL and OpenCL C output has no form of
``for ... in``, so there a loop that counts (``for i in n``, ``for i in 1..4``) becomes an index loop too, with its
end evaluated once.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import FreshNames, read_names
from .hub_types import call_name, iter_functions, type_from_node
from .resource_array_variables import is_resource_array
from .rewrite import child_slot_list, clone, get_child, replace_identifier, set_child
from .scoped_walk import ScopedWalker

__all__ = [
    "ArrayElementLoopError",
    "index_array_element_loops",
    "index_resource_array_loops",
]

_NATIVE = frozenset(
    {
        "metal",
        "directx",
        "hlsl",
        "opengl",
        "glsl",
        "webgl",
        "essl",
        "gles",
        "cgl",
        "crossgl",
    }
)
# Targets without any form of ``for ... in``.
_NO_COUNTING_LOOP = frozenset({"wgsl", "webgpu", "opencl"})
_INT = A.PrimitiveType("int")


class ArrayElementLoopError(TranslationDiagnostic):
    """A ``for ... in`` loop over a value that is neither an integer nor an array of known length."""

    def __init__(self, target, pattern, reason):
        self.missing_capabilities = (f"{target}.array-element-loop",)
        super().__init__(
            f"the loop 'for {pattern} in ...' {reason}; loop over an integer range and index the value instead",
            target=target,
            code=f"{CODE_PREFIX}{target}-array-element-loop-unsupported",
        )


class _Loops(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.names = FreshNames(program)
        self.indices = set()

    def _walk(self, node):
        if isinstance(node, A.ForInNode):
            self._walk(node.iterable)
            self.scope.push()
            self.scope.declare(node.pattern, node.binding_type or _INT)
            self._walk(node.body)
            self.scope.pop()
            return
        if isinstance(node, A.ASTNode):
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                # A block declares names as the walk reaches them, so its loops are replaced on the way.
                if isinstance(child, A.ForInNode) and not isinstance(node, A.BlockNode):
                    set_child(node, field, key, self.indexed(child))
        if isinstance(node, A.BlockNode):
            self.scope.push()
            for index, statement in enumerate(node.statements):
                if isinstance(statement, A.ForInNode):
                    node.statements[index] = statement = self.indexed(statement)
                self._walk(statement)
            self.scope.pop()
            return
        super()._walk(node)

    def indexed(self, loop):
        """The index loop for ``loop``, or ``loop`` itself when it counts."""
        if isinstance(loop.iterable, A.RangeNode):
            return self.counted(loop)
        iterable = loop.iterable
        array_type = self.scope.node_type(iterable)
        if array_type is None and isinstance(iterable, A.FunctionCallNode):
            array_type = self.scope.functions.get(call_name(iterable))
        while isinstance(array_type, A.ReferenceType):
            array_type = array_type.referenced_type
        if not isinstance(array_type, A.ArrayType):
            value = self.scope.infer(iterable)
            counts = value is None or (value.kind in "iu" and value.lanes == 1)
            if array_type is not None and value is None:
                counts = False
            if not counts or (loop.binding_type is not None and value is None):
                raise ArrayElementLoopError(
                    self.target,
                    loop.pattern,
                    "goes over a value that is neither an integer nor an array",
                )
            return self.counted(loop)
        if array_type.size is None:
            raise ArrayElementLoopError(
                self.target,
                loop.pattern,
                "goes over an array whose length only the host knows",
            )
        return self.index_loop(loop, array_type)

    def counted(self, loop):
        """The loop for ``for i in n`` or ``for i in a..b``."""
        if self.target not in _NO_COUNTING_LOOP:
            return loop
        span, start, operator = loop.iterable, A.LiteralNode(0, _INT), "<"
        end = span
        if isinstance(span, A.RangeNode):
            start, end = span.start, span.end
            operator = "<=" if span.inclusive else "<"
        before = []
        if not isinstance(end, A.LiteralNode):
            # The start is evaluated first, and neither may see the binding or a change made in the body.
            if not isinstance(start, A.LiteralNode):
                first = self.names.fresh(f"{loop.pattern}_start")
                before.append(A.VariableNode(first, _INT, start))
                start = A.IdentifierNode(first)
            last = self.names.fresh(f"{loop.pattern}_end")
            before.append(A.VariableNode(last, _INT, end))
            end = A.IdentifierNode(last)
        counted = A.ForNode(
            A.VariableNode(loop.pattern, _INT, start),
            A.BinaryOpNode(A.IdentifierNode(loop.pattern), operator, end),
            A.UnaryOpNode("++", A.IdentifierNode(loop.pattern), is_postfix=True),
            loop.body,
        )
        return A.BlockNode([*before, counted]) if before else counted

    def index_loop(self, loop, array_type):
        pattern = loop.pattern
        before = []
        array = self.once(loop.iterable, array_type, pattern, before)
        roots = read_names(array)
        size = array_type.size
        extents = () if isinstance(size, int) else read_names(size)
        body = loop.body
        if not isinstance(body, A.BlockNode):
            body = A.BlockNode([body])
        # A local of the body must not hide the array, and one named like the binding hides it from there on.
        self.names.hide(body, *roots, *extents, pattern)

        index = self.names.fresh(f"{pattern}_index")
        self.indices.add(index)
        element = A.ArrayAccessNode(array, A.IdentifierNode(index))
        binding = loop.binding_type
        reference = isinstance(binding, A.ReferenceType)
        value_type = binding.referenced_type if reference else binding
        if value_type is None or getattr(value_type, "name", None) == "auto":
            value_type = array_type.element_type
        source, bound = type_from_node(array_type.element_type), type_from_node(
            value_type
        )
        converted = source is not None and bound is not None and source != bound
        if reference and converted and binding.is_mutable:
            raise ArrayElementLoopError(
                self.target, pattern, "binds a reference to elements of another type"
            )
        if reference and not converted:
            replace_identifier(body, pattern, element)
        else:
            name = self.names.fresh(f"{pattern}_value") if pattern in roots else pattern
            if name != pattern:
                replace_identifier(body, pattern, A.IdentifierNode(name))
            body.statements.insert(0, A.VariableNode(name, value_type, element))

        if isinstance(size, int):
            extent = A.LiteralNode(size, _INT)
        else:
            extent = clone(size)
        counted = A.ForNode(
            A.VariableNode(index, _INT, A.LiteralNode(0, _INT)),
            A.BinaryOpNode(A.IdentifierNode(index), "<", extent),
            A.UnaryOpNode("++", A.IdentifierNode(index), is_postfix=True),
            body,
        )
        return A.BlockNode([*before, counted]) if before else counted

    def once(self, expression, declared, pattern, before):
        """``expression`` with each part that may change or act again moved into a local of ``before``."""
        if isinstance(expression, A.IdentifierNode):
            return expression
        if isinstance(expression, A.MemberAccessNode):
            owner = self.once(expression.object_expr, None, pattern, before)
            return A.MemberAccessNode(owner, expression.member)
        if isinstance(expression, A.ArrayAccessNode):
            owner = self.once(expression.array_expr, None, pattern, before)
            index = expression.index_expr
            if not (
                isinstance(index, A.LiteralNode)
                or (isinstance(index, A.IdentifierNode) and index.name in self.indices)
            ):
                value = self.scope.infer(index)
                unsigned = value is not None and value.kind == "u"
                index_type = A.PrimitiveType("uint") if unsigned else _INT
                name = self.names.fresh(f"{pattern}_selector")
                before.append(A.VariableNode(name, index_type, index))
                index = A.IdentifierNode(name)
            return A.ArrayAccessNode(owner, index)
        if declared is None:
            raise ArrayElementLoopError(
                self.target, pattern, "goes over a part of a computed value"
            )
        name = self.names.fresh(f"{pattern}_array")
        before.append(A.VariableNode(name, declared, expression))
        return A.IdentifierNode(name)


class _ResourceLoops(_Loops):
    """The loops over arrays of textures, samplers and images only."""

    def indexed(self, loop):
        if isinstance(loop.iterable, A.RangeNode):
            return loop
        declared = self.scope.node_type(loop.iterable)
        while isinstance(declared, A.ReferenceType):
            declared = declared.referenced_type
        return super().indexed(loop) if is_resource_array(declared) else loop


class _ParameterLoops(_Loops):
    """The loops over the array parameters of a function only."""

    def run(self, function, stage):
        self.parameters = {
            parameter.name for parameter in getattr(function, "parameters", None) or []
        }
        super().run(function, stage)

    def indexed(self, loop):
        array = loop.iterable
        if not (isinstance(array, A.IdentifierNode) and array.name in self.parameters):
            return loop
        declared = self.scope.node_type(array)
        while isinstance(declared, A.ReferenceType):
            declared = declared.referenced_type
        known = isinstance(declared, A.ArrayType) and declared.size is not None
        return super().indexed(loop) if known else loop


def index_array_element_loops(program, target) -> None:
    """Write each loop over the elements of an array as a loop over its indices."""
    target = str(target or "").lower()
    if (target in _NATIVE and target != "metal") or not _has_element_loops(program):
        return
    loops = _ParameterLoops if target == "metal" else _Loops
    loops(program, target).run_program()


def index_resource_array_loops(program, target) -> None:
    """The same for the loops over arrays of resources, which no target but Metal has in either form."""
    if _has_element_loops(program):
        _ResourceLoops(program, target).run_program()


def _has_element_loops(program):
    return isinstance(program, A.ShaderNode) and any(
        isinstance(node, A.ForInNode)
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
        for node in function.body.walk()
    )
