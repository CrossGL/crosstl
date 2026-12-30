"""Module-scope variables that nothing writes are ``const`` items in Rust output.

rust-gpu has no statics: its SPIR-V backend reports "globals are not supported yet" for ``static W: [f32; 4]``. An
initializer that is no constant expression in Rust, such as an operator on a glam vector, becomes a function.
"""

from __future__ import annotations

import pytest

import crosstl

from .test_codegen.test_rust_codegen import assert_generated_rust_smoke_compiles

HLSL = """
RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
static const float W[4] = {0.125, 0.25, 0.5, 1.0};
static const float2 V = float2(1, 2) * 2.0;
static const float R = radians(90.0);
static const float S = R * 2.0;
static const float TWO = 2.0, FOUR = TWO * 2.0;
static const float3x3 M = float3x3(1, 2, 3, 4, 5, 6, 7, 8, 9);
static const int N = 3;
static const int T[N * 2] = {1, 2, 3, 4, 5, 6};
static float g = 5.0;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    outp[0] = W[id.x] * fin[0] + V.y + R + S + FOUR;
    outp[1] = mul(M, float3(1, 0, 0)).y + T[id.x] + g;
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
constant Pair ORIGIN = {0.5, 2.0};
constant float3 AXES[2] = {float3(1, 0, 0), float3(0, 1, 0)};
kernel void probe(device float* outp [[buffer(0)]], uint3 id [[thread_position_in_grid]])
{
    outp[id.x] = ORIGIN.a + ORIGIN.b * AXES[id.x & 1].y;
}
"""


def translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    rust = crosstl.translate(str(path), backend="rust", format_output=False)
    assert "static " not in rust
    return rust


@pytest.mark.parametrize("name, source", [("g.hlsl", HLSL), ("g.metal", METAL)])
def test_rust_gpu_compiles_the_constants(tmp_path, name, source):
    assert_generated_rust_smoke_compiles(translate(tmp_path, name, source), tmp_path)


def test_hlsl_static_variables_are_constants(tmp_path):
    rust = translate(tmp_path, "globals.hlsl", HLSL)
    for line in (
        "const W: [f32; 4] = [0.125, 0.25, 0.5, 1.0];",
        "const FOUR: f32 = (TWO * 2.0);",
        "const M: Mat3 = Mat3::from_cols_array(",
        "const T: [i32; 6] = [1, 2, 3, 4, 5, 6];",
        # Not const in the source, but nothing writes it.
        "const G: f32 = 5.0;",
    ):
        assert line in rust


def test_initializers_rust_cannot_evaluate_are_functions(tmp_path):
    rust = translate(tmp_path, "globals.hlsl", HLSL)
    for name, result in (("V", "Vec2"), ("R", "f32"), ("S", "f32")):
        assert f"fn {name}() -> {result} {{" in rust
    assert "(V()).y" in rust and "(R() * 2.0)" in rust


def test_metal_constant_address_space_variables_are_constants(tmp_path):
    rust = translate(tmp_path, "globals.metal", METAL)
    assert "const ORIGIN: Pair = Pair::new(0.5, 2.0);" in rust
    assert (
        "const AXES: [Vec3; 2] = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];"
        in rust
    )


_NARROW = """
#include <metal_stdlib>
using namespace metal;
constant uchar code = 300;
constant short product = 200 * 300;
constant short offset = short(code) - 7;
constant ushort next_code = ushort(offset) + 65535;
kernel void probe(device int* outp [[buffer(0)]]) {
    outp[0] = code;
    outp[1] = product;
    outp[2] = offset;
    outp[3] = next_code;
}
"""


def test_narrow_global_initializers_convert_after_integer_promotion(tmp_path):
    rust = translate(tmp_path, "constants.metal", _NARROW)
    assert "const CODE: u8 = (300i32 as u8);" in rust
    assert "const PRODUCT: i16 = ((200 * 300) as i16);" in rust
    assert_generated_rust_smoke_compiles(rust, tmp_path)


def test_narrow_globals_keep_their_converted_values(tmp_path):
    from tests.kernel_value_helpers import kernel_values

    (output,) = kernel_values(tmp_path, _NARROW, "rust", [("i", [99] * 5)], 1)
    assert output == [44, -5536, 37, 36, 99]


SHADOWS = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { int o[]; };
const int SHIFT = 5;
const int scale = 7;
const int SCALE_3 = 12;

int adjust(int SCALE) {
    int SCALE_2 = SCALE + scale;
    return SCALE_2 + scale;
}

void main() {
    int i = o[0];
    o[0] = i + SHIFT;
    {
        int SHIFT = i + 1;
        o[1] = SHIFT;
        o[2] = adjust(SHIFT);
    }
    o[3] = SHIFT;
    o[4] = scale + SCALE_3;
}
"""


def test_constant_symbols_leave_local_and_parameter_patterns_free(tmp_path):
    rust = translate(tmp_path, "shadows.comp", SHADOWS)
    # The first two uppercase spellings are bindings. The next two are
    # separate constants, whichever is encountered first.
    assert "const SHIFT:" not in rust and "let SHIFT:" in rust
    assert "const SCALE:" not in rust and "adjust(SCALE: i32)" in rust
    assert "const SCALE_2:" not in rust
    assert "const SCALE_3:" in rust and "const SCALE_4:" in rust


def test_constant_uses_before_and_after_a_nested_binding(tmp_path):
    from tests.kernel_value_helpers import kernel_values

    (values,) = kernel_values(
        tmp_path,
        SHADOWS,
        "rust",
        [("i", [3] + [-7] * 5)],
        1,
        suffix=".comp",
    )
    assert list(values) == [8, 4, 18, 5, 19, -7]
