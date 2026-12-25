"""Subgroup shifts that fill the vacant lanes from a second value.

``WaveShuffleAndFillUp(value, fill, delta[, modulo])`` and ``WaveShuffleAndFillDown`` are Metal's
``simd_shuffle_and_fill_up`` and ``simd_shuffle_and_fill_down`` (MSL 4.1, section 6.10.2). They work on segments of
``modulo`` lanes, the whole subgroup when it is left out. With ``p`` the caller's position in its segment:

* up reads ``value`` from position ``p - delta``, and ``fill`` from position ``p - delta + modulo`` where
  ``p < delta``;
* down reads ``value`` from position ``p + delta``, and ``fill`` from position ``p + delta - modulo`` where that is
  the end of the segment or behind it.

A shift down by ``delta`` is therefore a shift up by ``modulo - delta`` with value and fill exchanged. The
generators of HLSL, GLSL, SPIR-V and Slang write the shift up, SPIR-V without ``modulo``, so
:func:`lower_subgroup_fills` turns the shift down into it. The other targets have neither. There a helper function reads both candidates with ``WaveReadLaneAt``, in
every lane, and selects one (see :mod:`.lane_reads`). Metal has both shifts.
"""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from ..wave_operations import WAVE_FILL_OPERATIONS
from .hub_types import HubType
from .lane_reads import lane_read, wave_operand_type
from .rewrite import call, is_pure
from .subgroup_rotations import WaveRotationLowering

__all__ = ["lower_subgroup_fills"]

_NATIVE_TARGETS = frozenset({"cgl", "metal"})
# The targets whose generators have neither shift.
_LANE_READ_TARGETS = frozenset(
    {"cuda", "hip", "mojo", "opencl", "rust", "webgpu", "wgsl"}
)
# The targets whose generators write the shift up over the whole subgroup only.
_WHOLE_SUBGROUP_TARGETS = frozenset({"spirv", "vulkan"})
_UP = "WaveShuffleAndFillUp"
_DOWN = "WaveShuffleAndFillDown"
_UINT = HubType("u", 32)


class _FillLowering(WaveRotationLowering):
    operations = WAVE_FILL_OPERATIONS
    first_number = 2

    def __init__(self, program, target):
        super().__init__(program, target)
        self.native = frozenset()

    def writes_shift_up(self, node):
        """Whether the target's generator writes ``node``, or would if it were the shift up."""
        count = len(node.arguments or [])
        if self.target in _WHOLE_SUBGROUP_TARGETS:
            return count == 3
        return self.target not in _LANE_READ_TARGETS

    def lowered(self, node):
        return super().lowered(node) and not (
            node.operation == _UP and self.writes_shift_up(node)
        )

    def signature(self, operation):
        return "takes a value, a fill value, a uint delta and an optional segment width"

    def visit(self, node):
        if not self.lowered(node):
            return
        arguments = list(node.arguments or [])
        if (
            self.writes_shift_up(node)
            and len(arguments) in self.operations[_DOWN]
            and all(map(is_pure, arguments[3:]))
        ):
            self.exchange(node, arguments)
            return
        super().visit(node)

    def exchange(self, node, arguments):
        """Write the shift down as the shift up of the exchanged values."""
        value, fill, delta, *modulo = arguments
        if wave_operand_type(self.scope, delta) != _UINT:
            delta = call("uint", [delta])
        width = (
            call("uint", [deepcopy(modulo[0])])
            if modulo
            else A.WaveOpNode("WaveGetLaneCount", [])
        )
        node.operation = _UP
        node.arguments = [fill, value, A.BinaryOpNode(width, "-", delta), *modulo]

    def helper_source(self, name, operation, count, value, spelling):
        width = ", uint width" if count == 4 else ""
        segment = "" if count == 4 else "    uint width = WaveGetLaneCount();\n"
        if operation == _UP:
            shifted = "position >= delta"
            sources = ("lane - delta", "lane + width - delta")
        else:
            shifted = "position + delta < width"
            sources = ("lane + delta", "lane + delta - width")
        return (
            f"{spelling} {name}({spelling} value, {spelling} fill, uint delta{width}) {{\n"
            f"{segment}"
            "    uint lane = WaveGetLaneIndex();\n"
            "    uint position = lane % width;\n"
            f"    bool shifted = {shifted};\n"
            f"    uint valueLane = shifted ? {sources[0]} : lane;\n"
            f"    uint fillLane = shifted ? lane : {sources[1]};\n"
            f"    {spelling} moved = {lane_read(value, spelling, 'value', 'valueLane')};\n"
            f"    {spelling} filled = {lane_read(value, spelling, 'fill', 'fillLane')};\n"
            "    if (shifted) {\n"
            "        return moved;\n"
            "    }\n"
            "    return filled;\n"
            "}\n"
        )


def lower_subgroup_fills(program, target) -> None:
    """Write ``program``'s filling shifts with the operations ``target`` has."""
    target = str(target or "")
    if target in _NATIVE_TARGETS or not isinstance(program, A.ShaderNode):
        return
    lowering = _FillLowering(program, target)
    if not any(map(lowering.lowered, program.walk())):
        return
    lowering.run_program()
    lowering.finish()
