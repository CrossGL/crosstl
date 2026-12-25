"""Overloads for ``half`` and ``float`` where both are ``float``, and ``mix`` of a scalar and a vector."""

import re

import pytest

import crosstl
from tests.spirv_friendly_names import friendly_spirv
from tools.coverage import validators

OVERLOADS = """#include <metal_stdlib>
using namespace metal;
half4 tint(half4 c, float k) { return c * half(k); }
half3 tint(half3 c, float k) { return tint(half4(c, 1.0h), k).rgb; }
half2x2 square(half2x2 m) { return m * m; }
float2x2 square(float2x2 m) { return m * m * 0.1; }
kernel void k(device float4* o [[buffer(0)]]) {
    o[0] = float4(float3(tint(half3(o[1].xyz), 0.1f)), 0.0);
    o[2] = float4(float2(square(half2x2(0.1h, 0.2h, 0.3h, 0.4h))[0]), square(float2x2(0.1, 0.2, 0.3, 0.4))[1]);
}
"""
MIXED = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float4* o [[buffer(0)]], device half4* h [[buffer(1)]]) {
    half4 b = h[0];
    o[0].xyz = float3(mix((half)0.04, b.rgb, b.a));
    o[1].xyz = mix(0.04f, o[2].xyz, o[2].w);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "source.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    checker = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if validators.available(checker):
        verdict = validators.validate(checker, code, "compute")
        assert verdict.accepted, verdict.log
    return code


def test_overloads_for_half_and_float_stay_apart(tmp_path):
    code = _translate(tmp_path, OVERLOADS, "wgsl")
    names = set(re.findall(r"\bfn (\w+)\(", code))
    assert {"tint", "tint_2", "square", "square_2"} <= names


def test_spirv_output_calls_each_overload(tmp_path):
    code = friendly_spirv(_translate(tmp_path, OVERLOADS, "vulkan"))
    assert "OpFunction %v3float" in code and "OpFunction %v4float" in code
    assert code.count("OpFunction %mat2") >= 2


FILLED = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float4* o [[buffer(0)]]) {
    float4 c = o[1];
    half3 h = half3(o[2].xyz);
    int3 i = int3(1);
    c.gb = 1;
    h.gb = 0;
    h.rb = 2.0;
    i.xz = 3u;
    o[0] = c + float4(float3(h), i.x + i.z);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "directx"])
def test_a_scalar_fills_the_named_components(tmp_path, target):
    code = _translate(tmp_path, FILLED, target)
    if target == "vulkan":
        assert code.count("OpCompositeInsert") == 8


@pytest.mark.parametrize(
    "target",
    ["metal", "directx", "opengl", "vulkan", "wgsl", "slang", "cuda", "hip", "opencl"],
)
def test_a_scalar_mixed_with_a_vector_is_widened(tmp_path, target):
    code = _translate(tmp_path, MIXED, target)
    if target == "directx":
        # One number for three components used to be rounded here.
        assert "lerp(float16_t3(" in code and "uint3(asuint16(lerp(" in code
    elif target == "metal":
        assert "mix(half3(" in code and "mix(float3(0.04)" in code
