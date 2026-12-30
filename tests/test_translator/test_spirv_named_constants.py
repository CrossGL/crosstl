"""Constants whose value names another constant, in SPIR-V output.

``constant Pair TABLE[2] = {FIRST, {...}}`` or ``constant float X = FIRST.b`` were stored as zeros: the value of a
module's variable must be a constant, and only literals were read as one.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

METAL = """#include <metal_stdlib>
using namespace metal;
struct Pair { float2 a; float b; };
struct Set { Pair pairs[2]; uint count; };
constant Pair FIRST = {float2(1, 2), 3};
constant Pair TABLE[2] = {FIRST, {float2(4, 5), 6}};
constant float WEIGHTS[3] = {1.5f, 2.5f, 3.5f};
constant float SCALE = 2.0f;
constant float SCALED[2] = {SCALE, SCALE * 3};
constant Set SET = {{FIRST, TABLE[1]}, 9u};
constant float SUM = FIRST.b + WEIGHTS[1];
constant float2 COPY = TABLE[1].a;
constant Set SETS[2] = {SET, {{TABLE[1], FIRST}, 7u}};
kernel void read(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[0] = TABLE[i].b; o[1] = TABLE[i + 1].a.y; o[2] = SCALED[i + 1]; o[3] = SET.pairs[i + 1].a.x; o[4] = float(SET.count);
    o[5] = SUM; o[6] = COPY.y; o[7] = SETS[i + 1].pairs[i].b; o[8] = SETS[i].pairs[i].b; o[9] = float(SETS[i + 1].count);
}
"""
HLSL = """
struct Pair { float2 a; float b; };
static const Pair FIRST = { float2(1, 2), 3 };
static const Pair TABLE[2] = { FIRST, { 4, 5, 6 } };
static const float3 AXES[2] = { float3(1, 2, 3), float3(4, 5, 6) };
static const float3 ROWS[3] = { AXES[1], AXES[0], float3(7, 8, 9) };
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    o[0] = TABLE[i].b; o[1] = TABLE[i + 1].a.y; o[2] = ROWS[i].z; o[3] = ROWS[i + 1].x;
}
"""


@pytest.mark.parametrize("target", [name for name in VALUE_TARGETS if name != "rust"])
@pytest.mark.parametrize(
    "source, suffix, expected",
    [
        (METAL, ".metal", [3, 5, 6, 4, 9, 5.5, 5, 6, 3, 7]),
        (HLSL, ".hlsl", [3, 5, 6, 1]),
    ],
    ids=["metal", "hlsl"],
)
def test_a_constant_holds_the_value_of_the_constant_it_names(
    tmp_path, source, suffix, expected, target
):
    buffers = [("f", (0.0,) * len(expected))]

    assert kernel_values(tmp_path, source, target, buffers, 1, suffix) == [expected]


def test_spirv_output_refuses_a_value_that_no_function_computes(tmp_path):
    # A library has no entry point that could store the value first.
    path = tmp_path / "library.hlsl"
    path.write_text("""
        cbuffer U : register(b0) { float c; };
        static float doubled = c * 2;
        export float scaled(float x) { return x * doubled; }
        """)
    with pytest.raises(
        ValueError, match="doubled has an initializer that is not a constant"
    ):
        crosstl.translate(str(path), "vulkan", format_output=False)
