"""HLSL constants whose value comes from a constant buffer.

``static const float2 texel = 1.0 / size;`` is a constant only in HLSL, where an entry point starts by computing it.
Metal, GLSL and Slang output declared a constant with a value that these languages don't take, and HLSL output refused
the program.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_kernel_on_cpu import run_metal_kernel

SOURCE = """
cbuffer Frame : register(b0) { float2 size; float scale; float weights[3]; };
static const float2 texel = 1.0 / size;
static const float2 halved = texel * 0.5;
static float running = scale * 2;
static float table[2] = { scale, weights[1] };
static const float later = running + 1;
static const uint COUNT = 3;
float weight(int i) { return weights[i] * scale; }
static const float second = weight(1);
RWStructuredBuffer<float> o : register(u1);
float next() { running += texel.x; return running; }
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    float sums[COUNT] = { halved.y, second, later };
    o[0] = next(); o[1] = next(); o[2] = table[id.x + 1]; o[3] = sums[0]; o[4] = sums[id.x + 1]; o[5] = sums[2];
}
"""
BLOCK = (2.0, 4.0, 3.0, 0.0, 5.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0)
EXPECTED = [6.5, 7.0, 6.0, 0.125, 18.0, 7.0]


@pytest.mark.parametrize("target", ["metal", *VALUE_TARGETS])
def test_a_constant_that_reads_a_constant_buffer_has_its_value(tmp_path, target):
    buffers = [("f", BLOCK), ("f", (0.0,) * len(EXPECTED))]
    if target == "metal":
        path = tmp_path / "kernel.hlsl"
        path.write_text(SOURCE)
        metal = crosstl.translate(str(path), "metal", format_output=False)
        written = run_metal_kernel(tmp_path, metal, buffers)
    else:
        written = kernel_values(tmp_path, SOURCE, target, buffers, 1, ".hlsl")

    assert written[1] == EXPECTED


@pytest.mark.parametrize("target", ["metal", "opengl", "directx", "slang", "cuda"])
def test_a_constant_of_constants_stays_one(tmp_path, target):
    path = tmp_path / "kernel.hlsl"
    path.write_text("""
        cbuffer Frame : register(b0) { float size; };
        static const float half_pi = 1.5;
        static const float pi = half_pi * 2;
        RWStructuredBuffer<float> o : register(u1);
        [numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { o[id.x] = pi * size; }
        """)
    text = crosstl.translate(str(path), target, format_output=False)

    assert "set_global_values" not in text


def test_rust_initializes_read_only_statics_from_the_bound_buffer(tmp_path):
    source = """
cbuffer Data : register(b0) { float seed; };
static float samples[2] = { seed, seed + 4.0 };
static float total = samples[0] + samples[1];
RWStructuredBuffer<float> dst : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    dst[0] = samples[id.x + 1];
    dst[1] = total;
}
"""
    buffers = [("f", (3.5, 0.0, 0.0, 0.0)), ("f", (-1.0, -1.0))]
    written = kernel_values(tmp_path, source, "rust", buffers, 1, ".hlsl")
    assert written[1] == [7.5, 11.0]
