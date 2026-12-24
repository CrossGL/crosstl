"""Texel fetches on cube textures, which WGSL output refuses.

``texelFetch`` and ``texelFetchOffset`` read one texel without a sampler. WGSL's counterpart, ``textureLoad``, is
defined for 1D, 2D, 2D array, 3D, multisampled, depth 2D and external textures, but not for cube textures, and GLSL
defines no ``texelFetch`` overload for cube samplers either. The WGSL emitter refuses these fetches with
:class:`WGSLCubeTexelFetchUnsupportedError` rather than write a ``textureLoad`` that naga rejects.
"""

from __future__ import annotations

from ..diagnostics import CODE_PREFIX, TranslationDiagnostic

__all__ = ["TEXEL_FETCHES", "WGSLCubeTexelFetchUnsupportedError"]

# Normalized names of the calls the WGSL emitter writes as textureLoad on a sampled texture.
TEXEL_FETCHES = frozenset({"texelfetch", "texelfetchoffset"})


class WGSLCubeTexelFetchUnsupportedError(TranslationDiagnostic):
    """A texel fetch on a cube texture, which no WGSL built-in performs."""

    def __init__(self, function_name, texture):
        self.function_name = function_name
        self.texture = texture
        self.missing_capabilities = ("wgsl.cube-texel-fetch",)
        super().__init__(
            f"WGSL target cannot lower {function_name}() on a cube texture ({texture}): WGSL defines no "
            "textureLoad for cube textures; use textureLod() with a direction instead",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-cube-texel-fetch-unsupported",
        )
