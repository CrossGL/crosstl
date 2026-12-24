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

Metal has such a loop, and the HLSL and GLSL generators write it themselves. WGSL and OpenCL C output has no form of
``for ... in``, so there a loop that counts (``for i in n``, ``for i in 1..4``) becomes an index loop too, with its
end evaluated once.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import ScopedRenamer, declared_names, read_names
from .hub_types import call_name, iter_functions, type_from_node
from .rewrite import child_slot_list, clone, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["ArrayElementLoopError", "index_array_element_loops"]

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


class _LoopRenamer(ScopedRenamer):
    """Renames the bindings of ``for ... in`` loops as well as variables."""

    def visit(self, node, renames):
        if not isinstance(node, A.ForInNode):
            super().visit(node, renames)
            return
        self.visit(node.iterable, renames)
        scope = dict(renames)
        if self.is_renamed(A.VariableNode(node.pattern, node.binding_type)):
            scope[node.pattern] = node.pattern = self.fresh(node.pattern)
        else:
            scope.pop(node.pattern, None)
        self.visit(node.body, scope)


class _Loops(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.taken = read_names(program) | declared_names(program)
        self.indices = set()

    def fresh(self, stem):
        name, index = stem, 1
        while name in self.taken:
            name, index = f"{stem}_{index}", index + 1
        self.taken.add(name)
        return name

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
                first = self.fresh(f"{loop.pattern}_start")
                before.append(A.VariableNode(first, _INT, start))
                start = A.IdentifierNode(first)
            last = self.fresh(f"{loop.pattern}_end")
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
        body = loop.body
        if not isinstance(body, A.BlockNode):
            body = A.BlockNode([body])
        # A local of the body must not hide the array, and one named like the binding hides it from there on.
        names = roots | {pattern}
        renamer = _LoopRenamer(self.taken, lambda node: node.name in names)
        renamer.statements(body.statements, {})

        index = self.fresh(f"{pattern}_index")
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
            self.replace(body, pattern, element)
        else:
            name = self.fresh(f"{pattern}_value") if pattern in roots else pattern
            if name != pattern:
                self.replace(body, pattern, A.IdentifierNode(name))
            body.statements.insert(0, A.VariableNode(name, value_type, element))

        size = array_type.size
        if isinstance(size, int):
            extent = A.LiteralNode(size, _INT)
        else:
            extent = A.FunctionCallNode(A.MemberAccessNode(clone(array), "length"), [])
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
                name = self.fresh(f"{pattern}_selector")
                before.append(A.VariableNode(name, index_type, index))
                index = A.IdentifierNode(name)
            return A.ArrayAccessNode(owner, index)
        if declared is None:
            raise ArrayElementLoopError(
                self.target, pattern, "goes over a part of a computed value"
            )
        name = self.fresh(f"{pattern}_array")
        before.append(A.VariableNode(name, declared, expression))
        return A.IdentifierNode(name)

    def replace(self, node, name, value):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if isinstance(child, A.IdentifierNode):
                callee = isinstance(node, A.FunctionCallNode) and field == "function"
                if child.name == name and not callee:
                    set_child(node, field, key, clone(value))
            else:
                self.replace(child, name, value)


def index_array_element_loops(program, target) -> None:
    """Write each loop over the elements of an array as a loop over its indices."""
    target = str(target or "").lower()
    if target in _NATIVE or not isinstance(program, A.ShaderNode):
        return
    if any(
        isinstance(node, A.ForInNode)
        for function in iter_functions(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
        for node in function.body.walk()
    ):
        _Loops(program, target).run_program()
