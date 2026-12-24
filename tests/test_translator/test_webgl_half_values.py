"""Half values in WebGL 2 output: GLSL ES 3.00 has no ``findMSB``, so the rounding helper finds the leading bit itself."""

import math
import re
import struct

import pytest

import crosstl
from tools.coverage import validators

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Uniforms { float4 tint; float strength; };
struct Varyings { float4 position [[position]]; float2 uv; half3 normal; };
fragment half4 shade(Varyings in [[stage_in]], texture2d<half> image [[texture(0)]],
                     sampler s [[sampler(0)]], constant Uniforms& u [[buffer(0)]]) {
    half4 colour = image.sample(s, in.uv);
    half lit = saturate(dot(normalize(in.normal), half3(0.0h, 1.0h, 0.0h)));
    colour.rgb *= lit;
    return mix(colour, half4(u.tint), half(u.strength)) * 2.0h;
}
"""
HLSL = """
float4 main(float3 n : N) : SV_Target {
    min16float3 h = n;
    min16float s = h.x * 2;
    return h.xyzz * s;
}
"""
BITS = """
#include <metal_stdlib>
using namespace metal;
struct Varyings { float4 position [[position]]; uint bits [[flat]]; };
fragment float4 unpack(Varyings in [[stage_in]]) {
    half2 value = as_type<half2>(in.bits);
    return float4(float2(value), float(as_type<uint>(value * 2.0h)), 1.0);
}
"""


@pytest.mark.parametrize(
    ("suffix", "source"), [(".metal", METAL), (".hlsl", HLSL), (".metal", BITS)]
)
def test_half_values_translate_to_webgl(tmp_path, suffix, source):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    generated = crosstl.translate(str(path), backend="webgl", format_output=False)
    assert "crossgl_round_half1(" in generated
    assert "findMSB" not in generated
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, "fragment")
        assert verdict.accepted, verdict.log


def test_the_leading_bit_of_every_half_significand(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL)
    generated = crosstl.translate(str(path), backend="webgl", format_output=False)
    written = re.search(r"uint leading = (.*);", generated).group(1)
    assert written == "(floatBitsToUint(float(rounded)) >> 23u) - 127u"
    for significand in range(1, 1025):
        bits = struct.unpack("<I", struct.pack("<f", significand))[0]
        assert (bits >> 23) - 127 == int(math.log2(significand))
