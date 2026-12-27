"""HLSL calls that a target has under another form.

- ``EvaluateAttributeSnapped(value, int2 offset)`` arrives as ``interpolateAtOffset`` with an integer offset, which
  counts sixteenths of a pixel (HLSL intrinsic reference, 4-bit signed fixed point). The offset of GLSL's
  ``interpolateAtOffset`` and of SPIR-V's ``InterpolateAtOffset`` is a ``vec2`` in pixels, so it is divided by 16 for
  every target but HLSL and Slang, which has the same function.
- ``WaveMultiPrefixCountBits(bit, mask)`` counts the lanes with a set bit in one partition. SPIR-V counts bits only
  over the whole subgroup, but its partitioned addition gives the count when each lane adds 0 or 1.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import INT32, UINT32, call_name
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["rewrite_hlsl_call_forms"]

_OFFSETS = frozenset({"interpolateAtOffset", "interpolate_at_offset"})
_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "directx", "hlsl", "slang"})
_SPIRV_TARGETS = frozenset({"vulkan", "spirv"})


def rewrite_hlsl_call_forms(program, target) -> int:
    """Rewrite the calls above for ``target`` in place; returns how many were rewritten."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    walker = _CallForms(program, target in _SPIRV_TARGETS)
    walker.run_program()
    return walker.rewritten


class _CallForms(ScopedWalker):
    def __init__(self, program, adds_bits):
        super().__init__(program)
        self.adds_bits = adds_bits
        self.rewritten = 0

    def visit(self, node):
        if isinstance(node, A.WaveOpNode):
            if self.adds_bits and node.operation == "WaveMultiPrefixCountBits":
                node.operation = "WaveMultiPrefixSum"
                node.arguments[0] = call("uint", [node.arguments[0]])
                self.rewritten += 1
            return
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in _OFFSETS or name in self.scope.functions:
            return
        if len(node.arguments or []) != 2:
            return
        offset = self.scope.infer(node.arguments[1])
        if offset is None or offset.scalar not in (INT32, UINT32):
            return
        # ``arguments`` and its ``args`` alias share one list.
        node.arguments[1] = A.BinaryOpNode(
            call("vec2", [node.arguments[1]]), "/", A.LiteralNode(16.0, "float")
        )
        self.rewritten += 1
