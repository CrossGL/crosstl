"""``mix(scalar, vector, t)`` with the scalar widened to the vector's type.

MSL and HLSL widen a scalar operand of ``mix`` and ``lerp`` beside a vector (Metal Shading Language Specification,
"Implicit Type Conversions"), so ``mix(0.04h, color.rgb, metal)`` is a ``half3``. Every other rule reads the type of the
call from its first operand: SPIR-V output refused the call, CUDA found no function for it, and HLSL output rounded
one component of a ``half3``. :func:`widen_mixed_operands` spells the conversion.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .lane_reads import type_spelling
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["widen_mixed_operands"]


class _Widener(ScopedWalker):
    infers_locals = True

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or len(node.arguments or []) != 3:
            return
        name = call_name(node)
        if name not in ("mix", "lerp") or name in self.scope.functions:
            return
        first, second = map(self.scope.infer, node.arguments[:2])
        if first is None or second is None or first.kind != "f" or second.kind != "f":
            return
        if first.lanes == 1 and second.lanes > 1:
            spelling = type_spelling(first.with_lanes(second.lanes))
            if spelling is not None:
                node.arguments[0] = call(spelling, [node.arguments[0]])
                node.args = node.arguments


def widen_mixed_operands(program) -> None:
    """Widen a scalar first operand of ``mix`` and ``lerp`` in ``program`` to the vector beside it."""
    if isinstance(program, A.ShaderNode):
        _Widener(program).run_program()
