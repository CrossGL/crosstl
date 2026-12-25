"""HLSL calls and blocks that another target has under another form (:mod:`crosstl.translator.semantics.hlsl_call_forms`)."""

from __future__ import annotations

import pytest

import crosstl
from tools.coverage import validators

COMPUTE = "[numthreads(8, 1, 1)]\nvoid main(uint g : SV_GroupIndex)\n"
LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}


def translate(tmp_path, source, backend, stage="compute"):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    language = LANGUAGES[backend]
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log + code
    return code


SNAPPED = """
float4 main(float2 uv : TEXCOORD0, nointerpolation int2 o : SNAP) : SV_Target
{
    return EvaluateAttributeSnapped(uv, int2(1, -3)).xyxy + EvaluateAttributeSnapped(uv, o).x;
}
"""


def test_a_snapped_offset_counts_sixteenths_of_a_pixel(tmp_path):
    glsl = translate(tmp_path, SNAPPED, "opengl", "fragment")
    assert "interpolateAtOffset(uv, (vec2(ivec2(1, (-3))) / 16.0))" in glsl
    assert "interpolateAtOffset(uv, (vec2(o) / 16.0))" in glsl
    spirv = translate(tmp_path, SNAPPED, "vulkan", "fragment")
    assert spirv.count("OpFDiv") == 2
    hlsl = translate(tmp_path, SNAPPED, "directx", "fragment")
    assert "EvaluateAttributeSnapped(uv, int2(1, -3))" in hlsl


VOTES = "RWStructuredBuffer<float4> values : register(u0);\n" + COMPUTE + """{
    float x = values[g].x;
    float all = WaveActiveAllTrue(x > 1);
    uint first = WaveIsFirstLane() + 3u;
    float4 sum = WaveActiveSum(x);
    sum += WaveActiveMax(x * 2) + QuadReadAcrossX(x);
    sum.x += WaveActiveAnyTrue(x > 2) * x;
    values[g] = sum + all + first;
}
"""


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_a_wave_result_converts_like_any_other_value(tmp_path, backend):
    code = translate(tmp_path, VOTES, backend)
    if backend == "directx":
        assert "float all = WaveActiveAllTrue((x > 1));" in code
        assert "float4 sum = WaveActiveSum(x);" in code


PARTITIONS = "RWStructuredBuffer<uint> values : register(u0);\n" + COMPUTE + """{
    uint4 mask = WaveMatch(g % 3);
    values[g] = WaveMultiPrefixCountBits(g > 2, mask);
}
"""


def test_partitioned_bit_counts_add_ones_in_spirv(tmp_path):
    spirv = translate(tmp_path, PARTITIONS, "vulkan")
    assert "OpGroupNonUniformIAdd" in spirv
    assert "PartitionedExclusiveScan" in spirv


TBUFFERS = """
cbuffer Constants : register(b0) { float4 a; };
tbuffer First : register(t0) { float4 b; float k[3]; };
tbuffer Second { float4 c; };
Texture2D image : register(t1);
SamplerState state : register(s0);
float4 main(float2 uv : TEXCOORD0) : SV_Target
{
    return a + b + k[1] + c + image.Sample(state, uv);
}
"""


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_a_tbuffer_may_share_its_register_number_with_a_cbuffer(tmp_path, backend):
    code = translate(tmp_path, TBUFFERS, backend, "fragment")
    if backend == "opengl":
        assert "layout(std140, binding = 0) uniform Constants" in code
        assert "1)) uniform First" in code
        assert "layout(std140, binding = 2) uniform Second" in code
