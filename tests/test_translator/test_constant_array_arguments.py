"""Constant arrays passed to functions by value, which C's array parameters do not take as they are."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
layout(std140, binding = 1) uniform Tables { vec4 rows[2]; };
const float K[3] = float[3](1.0, 2.0, 3.0);
float total(float w[3]) { return w[0] + w[1] + w[2]; }
float through(float w[3]) { return total(w); }
float changed(float w[3]) { w[1] = 5.0; return total(w); }
float lanes(vec4 r[2]) { return r[0].x + r[1].y; }
void main() {
    const float local[3] = float[3](o[0], 2.0, 3.0);
    o[1] = total(K) + through(K);
    o[2] = changed(K) + changed(local) + K[1];
    o[3] = total(local);
    UNIFORM
}
"""
PLAIN = SOURCE.replace("UNIFORM", "").replace(
    "layout(std140, binding = 1) uniform Tables { vec4 rows[2]; };\n", ""
)


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_the_functions_get_the_values(tmp_path, target):
    (values,) = kernel_values(
        tmp_path, PLAIN, target, [("f", [7, 0, 0, 0])], 1, suffix=".comp"
    )
    assert values == [7, 12, 9 + 15 + 2, 12]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl"])
def test_the_c_like_targets_compile(tmp_path, target):
    path = tmp_path / "kernel.comp"
    path.write_text(SOURCE.replace("UNIFORM", "o[4] = lanes(rows);"))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "opencl":
        assert "total(K_values)" in code
    else:
        assert "float total(const float w[3])" in code
        assert "float through(const float w[3])" in code
    if not validators.available(target):
        pytest.skip(f"needs the {target} compiler")
    result = validators.validate(target, code, "compute")
    assert result.accepted, result.log


def test_parameters_without_constants_stay_as_they_are(tmp_path):
    path = tmp_path / "kernel.comp"
    path.write_text(
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer Data { float o[]; };\n"
        "float total(float w[2]) { return w[0] + w[1]; }\n"
        "void main() { float v[2] = float[2](o[0], o[1]); o[2] = total(v); }"
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert "float total(float w[2])" in code


# ``last`` and ``whole`` are given a table, a member of a constant buffer and a buffer.
BY_REFERENCE = """
#include <metal_stdlib>
using namespace metal;
struct Block { float k[5]; };
float last(constant float (&t)[5]) { return t[4]; }
float whole(constant float (&t)[5], constant float (&w)[5]) { return t[3] * 10 + last(w) + last(t) * 100; }
float copied(constant array<float, 5>& t) { array<float, 5> own = t; own[0] = 9; return own[0] + own[4]; }
constant float table[5] = {1, 2, 3, 4, 50};
constant array<float, 5> other = {1, 2, 3, 4, 6};
kernel void run(device float* out [[buffer(0)]], constant float (&k)[5] [[buffer(1)]]) {
  out[0] = last(table); out[1] = last(k); out[2] = whole(table, k); out[3] = whole(k, table); out[4] = whole(k, k);
  out[5] = copied(other);
}
"""
MEMBER = """
#include <metal_stdlib>
using namespace metal;
struct Block { float k[5]; };
float last(constant float (&t)[5]) { return t[4]; }
constant float table[5] = {1, 2, 3, 4, 50};
kernel void run(device float* out [[buffer(0)]], constant Block& b [[buffer(1)]]) { out[0] = last(table) + last(b.k); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_reference_to_a_table_or_to_a_buffer(tmp_path, target):
    out = kernel_values(
        tmp_path,
        BY_REFERENCE,
        target,
        [("f", [0.0] * 6), ("f", [5, 6, 7, 8, 9])],
        1,
    )[0]
    assert out == [50, 9, 40 + 9 + 5000, 80 + 50 + 900, 80 + 9 + 900, 15]


def test_hlsl_passes_a_table_by_value(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(MEMBER)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "float last(in float t[5])" in code
    assert "last(table) + last(b.k)" in code
