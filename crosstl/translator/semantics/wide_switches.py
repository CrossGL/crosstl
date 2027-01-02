"""``switch`` statements on 64-bit integers, for targets whose ``switch`` takes 32 bits.

A selector and its labels have the type ``int`` or ``uint`` in GLSL (GLSL 4.60 section 6.2), and WGSL has no wider
integer (WGSL section 6.2.3). :func:`lower_wide_switches` numbers the labels: the selector becomes
``value == 4294967296 ? 0 : value == 7 ? 1 : -1`` and the cases ``case 0:`` and ``case 1:``, in their order, so that a
case still runs into the next one. The value is computed once, in a variable in front of the ``switch``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import call, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_wide_switches"]

_TARGETS = frozenset({"opengl", "glsl", "webgl", "wgsl"})
_NAME = "cgl_selector"


def lower_wide_switches(program, target) -> None:
    if target in _TARGETS and isinstance(program, A.ShaderNode):
        _Switches(program).run_program()


def _int(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


class _Switches(ScopedWalker):
    infers_locals = True

    def visit_slots(self, node, slots):
        # A switch is a statement, never a variable initializer.
        if isinstance(node, A.VariableNode):
            return
        for field, key in slots:
            child = get_child(node, field, key)
            if isinstance(child, A.SwitchNode):
                selected = self.scope.infer(child.expression)
                if selected is not None and selected.kind in "iu":
                    if selected.bits == 64 and selected.lanes == 1:
                        set_child(node, field, key, self.numbered(child, selected))

    def numbered(self, switch, selected):
        wide = "int64_t" if selected.kind == "i" else "uint64_t"
        value = A.VariableNode(
            self.name(), A.NamedType(wide), initial_value=switch.expression
        )
        labeled = [case for case in switch.cases if case.value is not None]
        selector = _int(-1)
        for number, case in reversed(list(enumerate(labeled))):
            same = A.BinaryOpNode(
                A.IdentifierNode(value.name), "==", call(wide, [case.value])
            )
            selector = A.TernaryOpNode(same, _int(number), selector)
            case.value = _int(number)
        switch.expression = selector
        return A.BlockNode([value, switch])

    def name(self):
        name, number = _NAME, 0
        taken = {function.name for function in iter_functions(self.program)}
        while name in taken or self.scope.lookup(name) is not None:
            number += 1
            name = f"{_NAME}_{number}"
        return name
