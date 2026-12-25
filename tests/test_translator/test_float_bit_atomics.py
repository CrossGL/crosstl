"""HLSL atomics on float memory, byte-address words and group-shared variables, run on Vulkan."""

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results
from tools.coverage import validators

FLOATS = """RWByteAddressBuffer bytes : register(u0);
RWStructuredBuffer<float> cells : register(u1);
RWStructuredBuffer<float> outp : register(u2);
float twice(uint at) { return cells[at] * 2.0; }
[numthreads(1, 1, 1)]
void main() {
    float old, was, prior;
    bytes.InterlockedExchangeFloat(4, 2.5, old);
    bytes.InterlockedCompareStoreFloatBitwise(8, 1.0, 3.0);
    bytes.InterlockedCompareExchangeFloatBitwise(12, 1.0, 3.0, prior);
    InterlockedExchange(cells[0], 7.0, was);
    InterlockedCompareStoreFloatBitwise(cells[1], 1.0, 2.0);
    InterlockedCompareExchangeFloatBitwise(cells[2], 1.0, 4.0, outp[3]);
    cells[3] += old + twice(0);
    outp[0] = old;
    outp[1] = was;
    outp[2] = prior;
}
"""
WORDS = """RWByteAddressBuffer bytes : register(u0);
RWStructuredBuffer<uint> outp : register(u1);
groupshared uint total;
groupshared uint cells[4];
[numthreads(1, 1, 1)]
void main() {
    uint old;
    int least;
    total = 3;
    cells[1] = 8;
    bytes.InterlockedAdd(0, 3);
    bytes.InterlockedAdd(0, 4, old);
    bytes.InterlockedMin(4, -5, least);
    bytes.InterlockedCompareStore(8, 1, 9);
    bytes.InterlockedCompareExchange(12, 1, 2, outp[3]);
    InterlockedAdd(total, old, outp[1]);
    InterlockedMax(cells[1], total, outp[2]);
    InterlockedExchange(cells[1], 30, outp[5]);
    InterlockedCompareExchange(total, 8, 40, old);
    outp[0] = old;
    outp[4] = uint(least);
    outp[6] = total + cells[1];
}
"""


def _bits(*values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "slang"])
def test_float_atomics_move_the_bits(tmp_path, target):
    buffers = [_bits(0, 1.5, 1, 5), _bits(6, 1, 1, 10), _bits(0, 0, 0, 0)]
    memory, cells, outp = _results(tmp_path, target, FLOATS, ".hlsl", buffers)
    assert memory == _bits(0, 2.5, 3, 5)
    assert cells == _bits(7, 2, 4, 25.5)
    assert outp == _bits(1.5, 6, 5, 1)


@pytest.mark.parametrize("target", ["wgsl", "vulkan", "slang"])
def test_word_atomics_return_the_previous_value(tmp_path, target):
    buffers = [[1, 7, 1, 5], [0] * 7]
    memory, outp = _results(tmp_path, target, WORDS, ".hlsl", buffers)
    assert memory == [8, 2**32 - 5, 9, 5]
    assert outp == [7, 3, 8, 5, 7, 8, 37]


def test_a_function_reads_the_atomic_buffer_it_is_passed(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        "RWStructuredBuffer<float> cells : register(u0);\n"
        "float first(RWStructuredBuffer<float> b) { return b[0]; }\n"
        "[numthreads(1, 1, 1)] void main() {\n"
        "    float was; InterlockedExchange(cells[1], first(cells), was); cells[2] = was; }\n"
    )
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "cells: array<atomic<u32>>;" in code
    assert "return bitcast<f32>(atomicLoad(&cells[0]));" in code
    assert "atomicExchange(&cells[1], bitcast<u32>(first()))" in code


def test_slang_keeps_the_interpolation_offset_and_queue_size(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(
        "AppendStructuredBuffer<float2> queue : register(u1);\n"
        "float4 main(float2 uv : TEXCOORD0) : SV_Target { uint n, s; queue.GetDimensions(n, s);\n"
        "    return float4(EvaluateAttributeSnapped(uv, int2(4, -3)), n, all(WaveActiveAllEqual(uv))); }\n"
    )
    code = crosstl.translate(str(path), backend="slang")
    assert "EvaluateAttributeSnapped(" in code and "int2(4, -3)" in code
    assert "queue.GetDimensions(n, s);" in code
    assert "bool2(WaveActiveAllEqual(value.x), WaveActiveAllEqual(value.y))" in code


def test_rust_compares_and_exchanges_the_bits(tmp_path):
    path = tmp_path / "kernel.hlsl"
    path.write_text(FLOATS, encoding="utf-8")
    code = crosstl.translate(str(path), "rust", format_output=False)
    assert "atomic_compare_exchange::<_" in code and ".to_bits()" in code
    if not validators.missing("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log + code
