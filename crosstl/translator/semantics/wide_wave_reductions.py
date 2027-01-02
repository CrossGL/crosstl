"""Sums, products, minima and maxima of 64-bit numbers over a subgroup, for targets that reduce 32-bit numbers only.

``GL_KHR_shader_subgroup``, Metal's ``simd_sum`` and WGSL's ``subgroupAdd`` reduce 32-bit integers, and Metal, WGSL and
GLSL ES have no ``double`` at all. The reduction over the subgroup is the one over the partition of its active lanes, so
``WaveActiveSum(x)`` becomes ``WaveMultiSum(x, WaveActiveBallot(true))``, which :mod:`.partitioned_waves` computes with
a loop that reads the value of every lane. :mod:`.wide_lane_moves` writes those reads with the words of the number.
"""

from __future__ import annotations

from .. import ast as A
from .lane_reads import wave_operand_type, wave_operation_names
from .partitioned_waves import lower_partitioned_wave_operations
from .scoped_walk import ScopedWalker
from .wide_lane_moves import WIDE_KINDS, move_wide_lanes_as_words

__all__ = ["lower_wide_waves"]

_PARTITIONED = {
    **{
        f"WaveActive{name}": f"WaveMulti{name}"
        for name in ("Sum", "Product", "Min", "Max")
    },
    **{f"WavePrefix{name}": f"WaveMultiPrefix{name}" for name in ("Sum", "Product")},
    **{
        f"WavePrefix{scope}{name}": f"WaveMultiPrefix{scope}{name}"
        for scope in ("Inclusive", "Exclusive")
        for name in ("Sum", "Product", "Min", "Max", "BitAnd", "BitOr", "BitXor")
    },
}


class _WideWaves(ScopedWalker):
    infers_locals = True

    def __init__(self, program, kinds):
        super().__init__(program)
        self.kinds = kinds
        self.found = []

    def visit(self, node):
        if not isinstance(node, A.WaveOpNode) or node.operation not in _PARTITIONED:
            return
        if len(node.arguments or []) != 1:
            return
        value = wave_operand_type(self.scope, node.arguments[0])
        if value is not None and value.bits == 64 and value.kind in self.kinds:
            self.found.append(node)


def lower_wide_waves(program, target) -> None:
    """Write the reductions and reads of other lanes' 64-bit numbers with operations on 32-bit words."""
    kinds = WIDE_KINDS.get(str(target or "").lower())
    if kinds is None or not isinstance(program, A.ShaderNode):
        return
    operations = set(wave_operation_names(program))
    if _PARTITIONED.keys().isdisjoint(operations):
        move_wide_lanes_as_words(program, target, operations=operations)
        return
    waves = _WideWaves(program, kinds)
    waves.run_program()
    for node in waves.found:
        node.operation = _PARTITIONED[node.operation]
        active = A.WaveOpNode(
            "WaveActiveBallot", [A.LiteralNode(True, A.PrimitiveType("bool"))]
        )
        node.arguments.append(active)
    if waves.found:
        lower_partitioned_wave_operations(program, target, wide=waves.found)
        # The new partition helpers can contain additional lane reads.
        operations = None
    move_wide_lanes_as_words(program, target, operations=operations)
