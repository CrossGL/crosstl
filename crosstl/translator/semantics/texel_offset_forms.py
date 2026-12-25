"""Texel offsets in forms that only HLSL has.

HLSL converts a scalar offset to a vector, ``t.SampleLevel(s, uv, 0.0, 0)``, and lets ``Texture2DMS.Load`` take an offset.
GLSL, MSL, SPIR-V, WGSL and Slang take a vector with a component for each dimension of the texture, and none on a
multisample texture. :func:`write_texel_offset_forms` writes:

* ``textureLodOffset(t, uv, lod, 1)`` on a 2D texture as ``textureLodOffset(t, uv, lod, ivec2(1))``;
* ``texelFetchOffset(ms, p, sample, o)`` as ``texelFetch(ms, p + o, sample)``, with ``p + ivec3(o, 0)`` on an array
  texture. The HLSL generator writes this one itself.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..validation import (
    OFFSET_DIMENSION_INTRINSIC_NAMES,
    texture_offset_argument_indices,
)
from .hub_types import call_name
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["write_texel_offset_forms"]

_CARRYING = frozenset({"", "cgl", "crossgl"})
_HLSL = frozenset({"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12"})
_CALLS = frozenset(OFFSET_DIMENSION_INTRINSIC_NAMES)
_DIMENSION = re.compile(r"[a-z]*(?:sampler|texture)([23])D(MS)?(Array)?", re.I)
_INT = A.PrimitiveType("int")


def write_texel_offset_forms(program, target) -> None:
    """Give the texel offsets of ``program`` the form the languages other than HLSL take."""
    target = str(target or "").lower()
    if target in _CARRYING or not isinstance(program, A.ShaderNode):
        return
    _Offsets(program, target).run_program()


def _is_zero(expr):
    if isinstance(expr, A.LiteralNode):
        return expr.value == 0 and not isinstance(expr.value, bool)
    return (
        isinstance(expr, A.FunctionCallNode)
        and call_name(expr) in ("ivec2", "ivec3")
        and bool(expr.arguments)
        and all(_is_zero(argument) for argument in expr.arguments)
    )


class _Offsets(ScopedWalker):
    def __init__(self, program, target):
        super().__init__(program)
        self.fetches = target not in _HLSL

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in _CALLS or not node.arguments:
            return
        arguments = list(node.arguments)
        texture = self.scope.node_type(arguments[0])
        while isinstance(texture, A.ArrayType):
            texture = texture.element_type
        shape = _DIMENSION.match(str(getattr(texture, "name", "") or ""))
        if shape is None:
            return
        dimension, multisample, layered = shape.groups()
        sampler = len(arguments) > 1 and self.scope.node_type(arguments[1])
        separate = str(getattr(sampler, "name", "") or "").lower().startswith("sampler")
        for index in texture_offset_argument_indices(name, separate, len(arguments)):
            kind = self.scope.infer(arguments[index])
            if kind is not None and kind.lanes == 1 and kind.kind in ("i", "u"):
                arguments[index] = call(f"ivec{dimension}", [arguments[index]])
        if multisample and self.fetches and name == "texelFetchOffset":
            position, sample, offset = arguments[1:4]
            if not _is_zero(offset):
                if layered:
                    offset = call("ivec3", [offset, A.LiteralNode(0, _INT)])
                position = A.BinaryOpNode(position, "+", offset)
            node.function = node.name = A.IdentifierNode("texelFetch")
            arguments = [arguments[0], position, sample]
        node.arguments = node.args = arguments
