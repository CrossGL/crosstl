"""Slang's ``f32tof16_`` is the conversion to half, which CrossGL writes ``float16_t(x)`` or ``f16vec3(v)``.

A call whose operand type is not known stays as it is, and so does a function the program defines itself.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_packed_functions"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})


class _PackedFunctions(ScopedWalker):
    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode):
                continue
            replacement = self._replacement(child)
            if replacement is not child:
                replacement.source_location = child.source_location
                set_child(node, field, key, replacement)

    def _replacement(self, node):
        name, arguments = call_name(node), list(node.arguments or [])
        if name in self.scope.functions:
            return node
        if name == "f32tof16_" and len(arguments) == 1:
            value = self.scope.infer(arguments[0])
            if value is None:
                return node
            half = "float16_t" if value.lanes == 1 else f"f16vec{value.lanes}"
            return call(half, arguments)
        return node


def lower_packed_functions(program, target) -> None:
    """Rename or replace these calls of ``program`` in place for ``target``."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _PackedFunctions(program).run_program()
