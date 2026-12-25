"""A structure that is zero in Rust output: the default of glam's matrices is the identity matrix."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Inner { float2x2 m; };
struct Outer { Inner i[2]; float3x3 n; float2x3 r; };
float total(Outer o) {
    return o.i[0].m[0][0] + o.i[1].m[1][1] + o.n[2][2] + o.n[0][0] + o.r[0][0] + 1.0;
}
kernel void probe(device float* results [[buffer(0)]]) {
    Outer o = Outer();
    results[0] = total(o) + total(Outer{});
}
"""


def test_the_matrices_of_a_zero_structure_are_zero(tmp_path):
    assert kernel_values(tmp_path, SOURCE, "rust", [("f", [9.0])], 1) == [[2.0]]


@pytest.mark.parametrize("matrix, glam", [("float2x2", "Mat2"), ("float4x4", "Mat4")])
def test_the_default_of_a_structure_names_the_zero_matrix(tmp_path, matrix, glam):
    path = tmp_path / "probe.metal"
    path.write_text(SOURCE.replace("float3x3", matrix))
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert f"n: {glam}::ZERO" in code
