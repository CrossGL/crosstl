"""Built-ins of HLSL, Metal and Slang that a target lacks, computed from the operations they stand for."""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SLANG = """[[vk::binding(0, 0)]] RWStructuredBuffer<int> given;
[[vk::binding(1, 0)]] RWStructuredBuffer<int> outp;
int next(inout int at) { at += 1; return given[at - 1]; }
[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
    int at = 0;
    float3 x = float3(given[0], given[1], given[2]);
    float3 y = float3(given[3], given[4], given[5]);
    float3 z = float3(given[6], given[7], given[8]);
    int3 middle = int3(median3(x, y, z));
    outp[0] = middle.x * 100 + middle.y * 10 + middle.z;
    // Each argument is computed once.
    outp[1] = int(median3(float(next(at)), float(next(at)), float(next(at))));
    outp[2] = at;
    int3 most = int3(max3(x, y, z));
    outp[3] = most.x * 100 + most.y * 10 + most.z;
    int3 least = int3(fmin3(x, y, z));
    outp[4] = least.x * 100 + least.y * 10 + least.z;
    outp[5] = int(divide(x, y).z * 8.0);
    float4 d = dst(float4(9.0, 3.0, 5.0, 9.0), float4(9.0, 2.0, 9.0, 7.0));
    outp[6] = int(d.x) * 1000 + int(d.y) * 100 + int(d.z) * 10 + int(d.w);
    int16_t4 bytes = unpack_s8s16((int8_t4_packed)0x80FF7F01u);
    outp[7] = bytes.x + bytes.y * 1000 + bytes.z * 1000000;
    outp[8] = bytes.w;
    outp[9] = int(asuint16(bytes.z));
    float none = asfloat(0x7FC00000u);
    outp[10] = int(fmax3(none, x.x, z.y)) * 10 + int(fmin3(z.y, none, none));
}
"""
WIDE_SUM = """RWStructuredBuffer<uint> outp : register(u0);
[numthreads(1, 1, 1)]
void main() {
    uint2 a = uint2(outp[0], outp[1]), b = uint2(outp[2], outp[3]);
    uint4 pair = AddUint64(uint4(a, b), uint4(b, b));
    uint2 one = AddUint64(a, b);
    outp[0] = one.x; outp[1] = one.y;
    outp[2] = pair.x; outp[3] = pair.y; outp[4] = pair.z; outp[5] = pair.w;
}
"""
FRAGMENT = """[shader("fragment")]
float4 main(float2 uv : TEXCOORD0) : SV_Target { clip(uv - 0.5); return float4(uv, 0.0, 1.0); }
"""


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "slang", "directx"])
def test_functions_have_the_documented_values(tmp_path, target):
    given = [1, 9, 6, 3, 7, 4, 2, 8, 5]
    _given, outp = _results(tmp_path, target, SLANG, ".slang", [given, [0] * 11])
    assert outp == [
        285, 6, 3, 396, 174, 12, 1657, 2**32 - 872999,
        2**32 - 128, 65535, 88,
    ]  # fmt: skip


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "slang"])
def test_sum_of_word_pairs_carries(tmp_path, target):
    words = [0xFFFFFFFF, 1, 2, 0x80000000, 0, 0]
    (outp,) = _results(tmp_path, target, WIDE_SUM, ".hlsl", [words])
    assert outp == [1, 0x80000002, 1, 0x80000002, 4, 0]


def test_clip_discards_in_wgsl(tmp_path):
    path = tmp_path / "shader.slang"
    path.write_text(FRAGMENT)
    code = crosstl.translate(str(path), "wgsl")
    assert "cgl_x.x < f32(0.0)) || (cgl_x.y < f32(0.0)" in code
    assert "discard;" in code


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    path = tmp_path / "shader.slang"
    path.write_text(
        "RWStructuredBuffer<float> outp;\nfloat divide(float a, float b) { return a - b; }\n"
        '[shader("compute")] [numthreads(1, 1, 1)] void main() { outp[0] = divide(outp[1], outp[2]); }\n'
    )
    assert "divide(" in crosstl.translate(str(path), "wgsl")


def test_a_whole_vector_vote_is_one_bool_in_slang(tmp_path):
    source = """#version 450
#extension GL_KHR_shader_subgroup_vote : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { vec4 v; uint o; };
void main() {
    bool e = subgroupAllEqual(v);
    o = subgroupAllEqual(v) ? 1u : 0u;
    if (subgroupAllEqual(v) && !subgroupAllEqual(v.yx)) { o += e ? 2u : 0u; }
}
"""
    path = tmp_path / "vote.comp"
    path.write_text(source, encoding="utf-8")
    slang = crosstl.translate(str(path), backend="slang")
    assert slang.count("WaveActiveAllEqual(") == 4
    assert "cgl_WaveActiveAllEqual" not in slang


def test_nested_builtins_in_an_initializer_reuse_the_replaced_operand(tmp_path):
    path = tmp_path / "narrow.slang"
    path.write_text(
        "RWStructuredBuffer<uint> outp;\n"
        '[shader("compute")] [numthreads(1, 1, 1)] void main() {\n'
        "    uint16_t first = uint16_t(outp[1]);\n"
        "    uint16_t second = asuint16(asint16(first));\n"
        "    outp[0] = uint(second);\n}\n"
    )
    output = crosstl.translate(str(path), "opengl", format_output=False)
    assert "asuint16(" not in output and "asint16(" not in output
    assert "bitfieldExtract(uint(bitfieldExtract(int(first), 0, 16)), 0, 16)" in output
