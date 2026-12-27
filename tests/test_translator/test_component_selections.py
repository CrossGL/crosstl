"""Selections and bit operations on whole vectors, and tables of constants."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

VECTORS = """
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void mixed(__global float4* a, __global uint4* b) {
  float4 low = a[0], high = a[1];
  a[2] = select(low, high, low < high);
  b[1] = ((b[0] ^ (b[0] << 2)) & (uint4)(0xffu)) | (b[0] >> 1);
}
"""
TABLE = """
__constant float weights[3] = { 0.25f, 0.5f, 2.0f };
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void weigh(__global float* values) {
  for (int i = 0; i < 3; i++) values[i] *= weights[i];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_each_component_is_selected(tmp_path, target):
    floats = [1.0, 5.0, 3.0, 8.0, 2.0, 4.0, 6.0, 7.0] + [0.0] * 4
    bits = [1, 6, 300, 9]
    results = kernel_values(
        tmp_path,
        VECTORS,
        target,
        [("f", floats), ("I", bits + [0] * 4)],
        1,
        suffix=".cl",
    )
    assert results[0][8:] == [2.0, 5.0, 6.0, 8.0]
    assert results[1][4:] == [((n ^ (n << 2)) & 0xFF) | (n >> 1) for n in bits]


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_bit_operations_of_vectors_are_functions(tmp_path, target):
    """CUDA's vector types have no operators."""
    path = tmp_path / "mixed.cl"
    path.write_text(VECTORS)
    code = crosstl.translate(str(path), backend=target)
    if target == "cuda":
        assert "cgl_uint4_xor(" in code


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "wgsl", "rust"))
def test_a_table_is_a_constant(tmp_path, target):
    results = kernel_values(
        tmp_path, TABLE, target, [("f", [4.0, 4.0, 4.0])], 1, suffix=".cl"
    )
    assert results == [[1.0, 2.0, 8.0]]


def test_a_table_leaves_its_binding_to_a_resource(tmp_path):
    """WGSL output writes the table as a ``const``, so its number does not clash with that of the image."""
    path = tmp_path / "blur.cl"
    path.write_text(
        "__constant sampler_t nearest = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;"
        "__constant float weights[2] = { 0.5f, 0.25f };"
        "__kernel void blur(__read_only image2d_t from, __write_only image2d_t to) {"
        "  int2 p = (int2)(get_global_id(0), get_global_id(1));"
        "  write_imagef(to, p, read_imagef(from, nearest, p) * weights[p.x & 1]);"
        "}"
    )
    code = crosstl.translate(str(path), backend="wgsl")
    assert "const weights" in code and code.count("@binding(0)") == 1


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_a_vector_is_scaled_by_a_reference(tmp_path, target):
    path = tmp_path / "scale.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void scale(device float2* v [[buffer(0)]], constant float& s [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) { v[i] = v[i] * s; }"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "cuda":
        assert "cgl_float2_mul_scalar(v[" in code
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log
