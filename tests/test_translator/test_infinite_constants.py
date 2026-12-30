"""Constants that are infinite or no number, which a WGSL const-expression cannot be."""

import math

import pytest
from tools.coverage import validators

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { int o[]; };
const float INF = 1.0 / 0.0;
const float FAR = 3.0e38;
const float LIMITS[3] = float[3](FAR * 10.0, 1.0, -INF);
const float BASE = 2.0;
const vec3 MIXED = vec3(BASE, INF, BASE);
float nearest = INF;
void main() {
    float x = float(o[8]);
    { float BASE = 7.0; o[0] = int(MIXED.x + MIXED.z + BASE); }
    o[1] = int(x < LIMITS[o[8]]) + 10 * int(x > LIMITS[o[8] + 2]);
    o[2] = int(x > -INF);
    const float big = 3.0e38;
    o[3] = int(x < big * 2.0) + 10 * int(x > -big * 2.0);
    o[4] = int(x < MIXED.y);
    o[5] = int(x < nearest);
    nearest = min(nearest, 4.0);
    o[6] = int(nearest);
    { float INF = 3.0; o[7] = int(INF); }
}
"""
VALUES = [11, 11, 1, 11, 1, 1, 4, 3, 0]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_infinite_constants_have_their_values(tmp_path, target):
    values = kernel_values(
        tmp_path, SOURCE, target, [("i", [0] * 9)], 1, suffix=".comp"
    )
    assert list(values[0]) == VALUES


METAL = """#include <metal_stdlib>
using namespace metal;
constant float FAR = INFINITY;
constant float2 RANGE = float2(-INFINITY, INFINITY);
kernel void farthest(device float* x [[buffer(0)]], device int* o [[buffer(1)]]) {
    o[0] = x[0] < FAR;
    o[1] = x[0] > RANGE.x && x[0] < RANGE.y;
    o[2] = x[0] < 1.0f / 0.0f;
    o[3] = isnan(NAN);
}
"""


def test_a_metal_constant_can_be_infinite(tmp_path):
    values = kernel_values(
        tmp_path, METAL, "wgsl", [("f", [2.0]), ("i", [0] * 4)], 1, suffix=".metal"
    )
    assert list(values[1]) == [1, 1, 1, 1]


def test_finite_constants_stay_constants(tmp_path):
    path = tmp_path / "k.comp"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="wgsl")
    assert "const FAR: f32" in code and "const BASE: f32" in code
    assert "const INF" not in code and "const MIXED" not in code
    if validators.missing("wgsl"):
        pytest.skip("no WGSL compiler")
    result = validators.validate("wgsl", code, "compute")
    assert result.accepted, result.log


@pytest.mark.parametrize(
    ("suffix", "kernel"),
    [
        (".cu", 'extern "C" __global__ void probe(float *values) { BODY }'),
        (
            ".hlsl",
            "RWStructuredBuffer<float> values : register(u0); [numthreads(1,1,1)] void main() { BODY }",
        ),
        (
            ".cgl",
            """shader sample { compute {
            layout(local_size_x = 1) in;
            RWStructuredBuffer<float> values @binding(0);
            void main() { BODY }
        } }""",
        ),
    ],
)
def test_wgsl_quotients_do_not_read_shadowed_limit_names(tmp_path, suffix, kernel):
    body = """
        float INFINITY = values[4];
        float NAN = values[5];
        float cgl_f32_from_bits = INFINITY + NAN;
        values[0] = 1.0 / 0.0;
        values[1] = -1.0 / 0.0;
        values[2] = 0.0 / 0.0;
        values[3] = 1.0 / -0.0;
        values[6] = INFINITY;
        values[7] = NAN;
        values[8] = cgl_f32_from_bits;
    """
    initial = [0] * 4 + [17, 23, 0, 0, 0, 53]
    (result,) = kernel_values(
        tmp_path,
        kernel.replace("BODY", body),
        "wgsl",
        [("f", initial)],
        1,
        suffix=suffix,
    )
    assert result[0] == math.inf and result[1] == -math.inf
    assert math.isnan(result[2]) and result[3] == -math.inf
    assert list(result[4:]) == [17, 23, 17, 23, 40, 53]


def test_wgsl_user_calls_and_generated_bit_casts_stay_distinct(tmp_path):
    source = """shader sample {
        float asfloat(uint bits) { return float(bits) + 2.0; }
        float uintBitsToFloat(uint bits) { return 3.0; }
        float intBitsToFloat(int bits) { return 4.0; }
        float cgl_f32_from_bits(uint bits) { return float(bits) + 1.0; }
        compute {
            layout(local_size_x = 1) in;
            RWStructuredBuffer<float> values @binding(0);
            void main() {
                float asfloat_fn = values[6];
                float cgl_f32_from_bits_2 = values[7];
                values[0] = INFINITY;
                values[1] = 0.0 / 0.0;
                values[2] = asfloat(7u) + asfloat_fn;
                values[3] = cgl_f32_from_bits(8u) + cgl_f32_from_bits_2;
                values[4] = uintBitsToFloat(2139095040u) + 1.0;
                values[5] = intBitsToFloat(2139095040) + 1.0;
            }
        }
    }"""
    initial = [0] * 6 + [17, 23]
    (result,) = kernel_values(
        tmp_path, source, "wgsl", [("f", initial)], 1, suffix=".cgl"
    )
    assert result[0] == math.inf and math.isnan(result[1])
    assert list(result[2:]) == [26, 32, 4, 5, 17, 23]


def test_wgsl_user_overloads_leave_scalar_bit_casts_to_the_builtin(tmp_path):
    path = tmp_path / "bits.cgl"
    path.write_text("""
        shader sample {
            float asfloat(uint x, uint y) { return float(x + y); }
            float uintBitsToFloat(uvec2 bits) { return float(bits.x + bits.y); }
            compute {
                layout(local_size_x = 1) in;
                RWStructuredBuffer<float> values @binding(0);
                void main() {
                    values[0] = asfloat(2139095040u);
                    values[1] = -uintBitsToFloat(2139095040u);
                    values[2] = asfloat(6u, 7u);
                    values[3] = uintBitsToFloat(uvec2(13u, 15u));
                }
            }
        }
    """)
    code = crosstl.translate(path, backend="wgsl", format_output=False)
    assert code.count("cgl_f32_from_bits(bitcast<u32>(2139095040u))") == 2
    (values,) = run_code(tmp_path, "wgsl", code, [("f", [0] * 4)], 1)
    assert list(values) == [math.inf, -math.inf, 13, 28]
