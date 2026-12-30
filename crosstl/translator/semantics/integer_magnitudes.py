"""``abs`` and ``sign`` of unsigned and of 16-bit integers, for targets that do not take them.

HLSL's ``abs`` and ``sign`` accept every number (HLSL intrinsic reference): ``abs`` of a ``uint`` is the ``uint`` and its
``sign`` the ``int`` 0 or 1. GLSL and SPIR-V have neither, WGSL and Slang have no ``sign`` for them, and SPIR-V's
``SSign`` of 3000000000 is -1. :func:`write_integer_magnitudes` leaves ``abs`` out and writes ``sign(u)`` as
``int(min(u, 1u))``.

HLSL output keeps both, but takes the ``sign`` of an ``int16_t`` as ``sign(int(i))``: DXC writes invalid SPIR-V for the
short form. A function that the program declares keeps its calls.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import UINT32, call_name
from .lane_reads import type_spelling
from .rewrite import call, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["FUNCTIONS", "write_integer_magnitudes"]

FUNCTIONS = ("abs", "sign")
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
# Targets that write ``sign`` of a 64-bit unsigned integer themselves.
_WIDE_SIGN_TARGETS = frozenset({"vulkan", "spirv"})
_HLSL_TARGETS = frozenset({"directx", "hlsl"})


def _signed(value, operand):
    return call("int" if value.lanes == 1 else f"ivec{value.lanes}", [operand])


class _Magnitudes(ScopedWalker):
    infers_locals = True

    def __init__(self, program, target):
        super().__init__(program)
        self.target = target
        self.magnitude = (
            self._hlsl_magnitude if target in _HLSL_TARGETS else self._magnitude
        )

    def visit_slots(self, node, slots):
        for field, key in slots:
            child = get_child(node, field, key)
            if (
                not isinstance(child, A.FunctionCallNode)
                or call_name(child) not in FUNCTIONS
                or call_name(child) in self.scope.functions
                or len(child.arguments or []) != 1
            ):
                continue
            value = self.scope.infer(child.arguments[0])
            if value is not None:
                replacement = self.magnitude(
                    call_name(child), value, child.arguments[0]
                )
                if replacement is not None:
                    set_child(node, field, key, replacement)

    def _hlsl_magnitude(self, name, value, operand):
        if name == "sign" and value.kind == "i" and value.bits < 32:
            return call("sign", [_signed(value, operand)])
        return None

    def _magnitude(self, name, value, operand):
        if value.kind != "u":
            return None
        if name == "abs":
            return operand
        if "min" in self.scope.functions:
            return None
        if value.bits < 32:
            value = UINT32.with_lanes(value.lanes)
            operand = call(type_spelling(value), [operand])
        if value.bits == 64:
            if self.target in _WIDE_SIGN_TARGETS:
                return None
            spelling = "uint64_t" if value.lanes == 1 else f"u64vec{value.lanes}"
        else:
            spelling = type_spelling(value)
        one = call(spelling, [A.LiteralNode(1, A.PrimitiveType("int"))])
        return _signed(value, call("min", [operand, one]))


def write_integer_magnitudes(program, target) -> None:
    """Write out ``abs`` and ``sign`` of integers in ``program`` that ``target`` does not take."""
    target = str(target or "").lower()
    if target not in _KEEPING_TARGETS and isinstance(program, A.ShaderNode):
        _Magnitudes(program, target).run_program()
