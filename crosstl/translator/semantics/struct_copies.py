"""Conversions of a structure to its own type, replaced by the structure.

``S(value)`` and ``(S)value`` copy ``value`` when it already is an ``S`` (C++17 [expr.static.cast]/4 and
[dcl.init]/17.6), and Metal, CUDA and HLSL sources write that in templates, where the target type and the argument
type happen to be the same: ``static_cast<U>(value)``.

A CrossGL structure constructor sets one member for each argument, so the generators read ``S(value)`` as a structure
whose first member is ``value``. :func:`unwrap_struct_copies` removes the conversion before any of them sees it.
Metal and the other targets copy a structure on assignment, argument passing and return, so the value alone does the
same.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["unwrap_struct_copies"]


def unwrap_struct_copies(program) -> int:
    """Replace each conversion of a structure to its own type in place; returns how many were replaced."""
    if not isinstance(program, A.ShaderNode):
        return 0
    walker = _CopyWalker(program)
    if walker.scope.structs:
        walker.run_program()
    return walker.unwrapped


class _CopyWalker(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.unwrapped = 0

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            # The walker declares a variable instead of visiting it; its initializer is rewritten first.
            for field, key in list(child_slots(node)):
                self._walk(get_child(node, field, key))
            self.visit(node)
            self.scope.declare(node.name, node.var_type)
            return
        super()._walk(node)

    def visit(self, node):
        # Children are visited first, so `S(S(value))` leaves the value alone.
        for field, key in list(child_slots(node)):
            value = self._copied_value(get_child(node, field, key))
            if value is not None:
                set_child(node, field, key, value)
                self.unwrapped += 1

    def _copied_value(self, node):
        if isinstance(node, A.CastNode):
            target, value = _type_name(node.target_type), node.expression
        elif isinstance(node, A.FunctionCallNode):
            arguments = node.arguments
            if not isinstance(arguments, list) or len(arguments) != 1:
                return None
            target, value = call_name(node), arguments[0]
        else:
            return None
        if target not in self.scope.structs or self._struct_name(value) != target:
            return None
        return value

    def _struct_name(self, expr):
        name = _type_name(self.scope.node_type(expr))
        if name is None and isinstance(expr, A.FunctionCallNode):
            called = call_name(expr)
            if called in self.scope.structs:
                return called
            name = _type_name(self.scope.functions.get(called))
        return name if name in self.scope.structs else None


def _type_name(type_node):
    if isinstance(type_node, A.ReferenceType):
        type_node = type_node.referenced_type
    if isinstance(type_node, A.NamedType) and not type_node.generic_args:
        return type_node.name
    return (
        getattr(type_node, "name", None)
        if isinstance(type_node, A.PrimitiveType)
        else None
    )
