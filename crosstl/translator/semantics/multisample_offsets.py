"""Texel offsets on multisampled textures, added to the coordinate.

HLSL's ``Texture2DMS.Load(P, sample, offset)`` reads the texel at ``P + offset``. CrossGL keeps it as
``texelFetchOffset(t, P, sample, offset)``, which GLSL, MSL, WGSL and Slang have no multisampled form of (GLSL 4.60
section 8.9.4 lists no ``sampler2DMS`` overload). For every target but HLSL, :func:`add_multisample_offsets` writes
``texelFetch(t, P + offset, sample)``; the offset leaves an array's layer alone.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call
from .scoped_walk import ScopedWalker
from .texture_float_operands import resource_type_name
from .texture_residency import HLSL_TARGETS

__all__ = ["add_multisample_offsets"]

_KEEPING_TARGETS = HLSL_TARGETS | {"cgl", "crossgl"}


class _Offsets(ScopedWalker):
    def visit(self, node):
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) != "texelFetchOffset"
            or "texelFetchOffset" in self.scope.functions
            or len(node.arguments) not in (4, 5)
        ):
            return
        name = str(resource_type_name(self.scope.node_type(node.arguments[0])))
        if "2DMS" not in name:
            return
        *_, coordinate, _sample, offset = node.arguments
        position = self.scope.infer(coordinate)
        if position is None or position.lanes not in (2, 3):
            return
        if position.kind == "u":
            coordinate = call(f"ivec{position.lanes}", [coordinate])
        if position.lanes == 3:
            offset = call("ivec3", [offset, A.LiteralNode(0, A.PrimitiveType("int"))])
        # ``arguments`` and its ``args`` alias share one list.
        del node.arguments[-1]
        node.arguments[-2] = A.BinaryOpNode(coordinate, "+", offset)
        node.function = A.IdentifierNode("texelFetch")


def add_multisample_offsets(program, target) -> None:
    """Add the offsets of ``program``'s multisampled fetches to their coordinates for ``target``."""
    if str(target or "").lower() not in _KEEPING_TARGETS and isinstance(
        program, A.ShaderNode
    ):
        _Offsets(program).run_program()
