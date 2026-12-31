"""Products of matrices from HLSL: elements as factors, and transposed matrices that aren't square."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

ELEMENTS = """
RWStructuredBuffer<float> i : register(u0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    float2x3 m = float2x3(i[0], i[1], i[2], i[3], i[4], i[5]);
    float1x3 row = float1x3(i[1], i[2], i[3]);
    float2x3 a = m._12 * m;
    float2x3 b = m * (-m)._m11;
    float2x3 c = row._13 * m;
    m *= m._22;
    o[0] = a._21;
    o[1] = b._m02;
    o[2] = c._m00;
    o[3] = m._m12;
    float2 v = m._m00_m11 * m._m01;
    o[4] = v.x + v.y;
}
"""

TRANSPOSED = """
RWStructuredBuffer<float4> i : register(u0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    float4x4 world = float4x4(i[0], i[1], i[2], i[3]);
    float3x4 m = mul(float3x4(i[0], i[1], i[2]), transpose(world));
    float4x2 n = mul(transpose(world), transpose(float2x4(i[1], i[3])));
    o[0] = m._m01;
    o[1] = m._m20;
    o[2] = m._m23;
    o[3] = n._m10;
    o[4] = n._m31;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_element_scales_a_matrix(tmp_path, target):
    buffers = [("f", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), ("f", [0.0] * 5)]
    values = kernel_values(
        tmp_path, ELEMENTS, target, buffers, 1, ".hlsl", dx_layout=target == "directx"
    )[1]
    # The elements of m are 12, 18, 24, 30, 36 and 42 at the end.
    assert values == [15.0, -24.0, 10.0, 42.0, 12.0 * 18.0 + 36.0 * 18.0]


@pytest.mark.parametrize("target", TARGETS)
def test_products_of_transposed_matrices(tmp_path, target):
    rows = [[1, 2, 0, 1], [3, 1, 4, 1], [0, 2, 1, 5], [2, 2, 3, 1]]
    buffers = [("f", [float(v) for row in rows for v in row]), ("f", [0.0] * 5)]
    values = kernel_values(
        tmp_path, TRANSPOSED, target, buffers, 1, ".hlsl", dx_layout=target == "directx"
    )[1]

    def dot(left, right):
        return float(sum(a * b for a, b in zip(left, right)))

    columns = list(zip(*rows))
    assert values == [
        dot(rows[0], rows[1]),
        dot(rows[2], rows[0]),
        dot(rows[2], rows[3]),
        dot(columns[1], rows[1]),
        dot(columns[3], rows[3]),
    ]


def test_matrices_multiply_before_they_are_transposed(tmp_path):
    source = tmp_path / "products.hlsl"
    source.write_text(TRANSPOSED)
    code = crosstl.translate(str(source), backend="opengl", format_output=False)
    assert "mat4x3 m = transpose((world * mat3x4(i[0], i[1], i[2])));" in code
    square = TRANSPOSED.replace("float3x4(i[0]", "float4x4(i[3], i[0]")
    source.write_text(square.replace("float3x4 m", "float4x4 m"))
    code = crosstl.translate(str(source), backend="opengl", format_output=False)
    assert "transpose(mat4(i[3], i[0], i[1], i[2])) * transpose(world)" in code


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_a_matrix_of_columns_is_not_transposed_twice(tmp_path, target):
    source = tmp_path / "columns.hlsl"
    source.write_text(TRANSPOSED)
    code = crosstl.translate(str(source), backend=target, format_output=False)
    assert "transpose(transpose(" not in code
    assert "float4x4 world = float4x4(i[0], i[1], i[2], i[3]);" in code
