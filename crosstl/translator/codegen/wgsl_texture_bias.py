"""GLSL's bias form of ``texture()`` on WGSL output.

``texture(gsampler, P, bias)`` adds ``bias`` to the implicit level of detail (GLSL 4.60 section 8.9.2). The WGSL
emitter writes it as ``textureSampleBias(t, s, coords, [array_index,] bias)`` with the texture's split sampler, and
the four-argument form ``texture(t, s, P, bias)``, which HLSL ``SampleBias`` and Metal ``sample(s, P, bias(b))``
import as, with its explicit sampler. WGSL defines ``textureSampleBias`` only for ``texture_2d``,
``texture_2d_array``, ``texture_3d``, ``texture_cube`` and ``texture_cube_array`` with a non-comparison ``sampler``
(WGSL section 17.7.9), so a bias on a depth texture or through a comparison sampler is refused with
:class:`WGSLTextureBiasUnsupportedError`, as is a bias on an element of a sampled texture array selected at run time,
which the emitter reads through a dispatch helper that takes no bias.

``textureSampleBias`` needs implicit derivatives, which WGSL has only in fragment shaders. ``legalize_implicit_lod``
refuses a bias reached from a vertex stage and leaves compute stages to the emitters; the WGSL emitter refuses a bias
in a compute entry point with ``ImplicitLodStageUnsupportedError``. A shadow sampler with its split sampler does not
reach the emitter with a bias, because ``legalize_shadow_samples`` refuses it (WGSL has no biased comparison); with an
explicit sampler it is refused here as a depth texture. Integer samplers are refused by :mod:`.wgsl_integer_textures`.

A 1D texture has no ``textureSampleBias`` either, but ``textureSampleLevel`` takes one. The implicit level of a 1D
texture is ``log2(max(|du/dx|, |du/dy|) * width)`` (see :mod:`.wgsl_texture_grad_1d`), so the helper
``crosstl_sample_bias_1d`` adds the bias to that level. It is a function because it reads the coordinate three times.
"""

from __future__ import annotations

import re

from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .wgsl_texture_grad_1d import SMALLEST_NORMAL_F32

__all__ = [
    "SAMPLE_BIAS_1D",
    "WGSLTextureBiasUnsupportedError",
    "has_texture_sample_bias",
    "wgsl_texture_bias_helpers",
]

SAMPLE_BIAS_1D = "crosstl_sample_bias_1d"
_SAMPLE_BIAS_1D_HELPER = f"""fn {SAMPLE_BIAS_1D}(source: texture_1d<f32>, filtered: sampler, u: f32, bias: f32) -> vec4<f32> {{
    let width = f32(textureDimensions(source));
    let rho = max(abs(dpdx(u)), abs(dpdy(u))) * width;
    return textureSampleLevel(source, filtered, u, log2(max(rho, {SMALLEST_NORMAL_F32})) + bias);
}}"""

# The WGSL sampled texture types that have a textureSampleBias overload (WGSL section 17.7.9).
TEXTURE_SAMPLE_BIAS_TEXTURES = frozenset(
    {
        "texture_2d",
        "texture_2d_array",
        "texture_3d",
        "texture_cube",
        "texture_cube_array",
    }
)


class WGSLTextureBiasUnsupportedError(TranslationDiagnostic):
    """A ``texture()`` bias that no ``textureSampleBias`` overload takes."""

    def __init__(self, function_name, texture, reason):
        self.function_name = function_name
        self.texture = texture
        self.missing_capabilities = ("wgsl.texture-sample-bias",)
        super().__init__(
            f"WGSL target cannot lower {function_name}() with a bias on {texture}: {reason}",
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-texture-bias-unsupported",
        )


def has_texture_sample_bias(texture_type):
    """Whether ``texture_type``, a WGSL sampled texture type such as ``texture_2d<f32>``, has a bias overload."""
    return re.sub(r"<[^>]*>$", "", texture_type or "") in TEXTURE_SAMPLE_BIAS_TEXTURES


def wgsl_texture_bias_helpers(codegen):
    """The helper for a bias on 1D textures, where a generated call uses it."""
    return _SAMPLE_BIAS_1D_HELPER if codegen._samples_1d_with_bias else ""
