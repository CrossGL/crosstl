"""Members that HLSL packs behind the last column of a matrix, in structures and arrays of a constant buffer."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("vulkan", "opengl", "wgsl", "slang", "directx")

NESTED = """
struct Rows { float3x3 m; };
struct Part { float2x3 m; float k; };
cbuffer Scene : register(b0) {
    Rows first;
    float after;
    Part parts[2];
    float scale;
    float3x3 pair[2];
    float last;
};
RWStructuredBuffer<float> o : register(u1);
float total(Part part) { return part.m[1][2] + 100 * part.k; }
[numthreads(1, 1, 1)]
void main() {
    o[0] = after;
    o[1] = scale;
    o[2] = last;
    o[3] = first.m[1][2];
    o[4] = pair[1][2][1];
    Part part = parts[1];
    o[5] = part.k + 100 * part.m[0][1];
    o[6] = total(parts[0]);
    float3x3 copy[2] = pair;
    o[7] = copy[1][0][2];
    o[8] = mul(pair[1], float3(1, 2, 3)).y;
    uint i = uint(o[9]);
    o[9] = parts[i].m[1][i] + pair[i][i][i];
}
"""


def _values(tmp_path, source, target, words):
    buffers = [("f", [float(i + 1) for i in range(64)]), ("f", words)]
    folder = tmp_path / target
    folder.mkdir()
    return kernel_values(
        folder,
        source,
        target,
        buffers,
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )[-1]


@pytest.mark.parametrize("target", TARGETS)
def test_members_behind_a_nested_matrix(tmp_path, target):
    # Registers of 4 floats: ``first.m`` has 0 to 2, ``after`` is the last float of register 2.
    # A matrix ``m`` has its columns in registers, so ``m[row][column]`` is float ``4 * column + row``.
    def at(register, row, column):
        return 4.0 * (register + column) + row + 1

    after = 12.0
    parts = [3, 6]
    scale = 4 * 8 + 3 + 1.0
    pair = [9, 12]
    last = 4 * 14 + 3 + 1.0
    k = [4 * (part + 2) + 2 + 1.0 for part in parts]
    want = [
        after,
        scale,
        last,
        at(0, 1, 2),
        at(pair[1], 2, 1),
        k[1] + 100 * at(parts[1], 0, 1),
        at(parts[0], 1, 2) + 100 * k[0],
        at(pair[1], 0, 2),
        sum((column + 1) * at(pair[1], 1, column) for column in range(3)),
        at(parts[1], 1, 1) + at(pair[1], 1, 1),
    ]
    words = [0.0] * 9 + [1.0]
    assert _values(tmp_path, NESTED, target, words) == want


TWO_BLOCKS = """
struct Part { float3x3 m; float k; };
cbuffer Packed : register(b0) { Part part; };
ConstantBuffer<Part> whole : register(b2);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    Part both[2] = {part, whole};
    o[0] = both[0].k + 100 * both[1].k;
    o[1] = both[0].m[1][2] + 100 * both[1].m[2][0];
}
"""


def test_one_structure_in_two_blocks(tmp_path):
    first = [float(i + 1) for i in range(12)]
    buffers = [("f", first), ("f", [0.0, 0.0]), ("f", [2 * value for value in first])]
    result = kernel_values(tmp_path, TWO_BLOCKS, "vulkan", buffers, 1, suffix=".hlsl")
    assert result[1] == [12.0 + 100 * 24.0, 10.0 + 100 * 6.0]


ARRAYS = """
cbuffer Weights : register(b0) { float weights[3]; };
RWStructuredBuffer<float> o : register(u1);
float total(float values[3]) { return values[0] + 10 * values[1] + 100 * values[2]; }
[numthreads(1, 1, 1)]
void main() {
    float copy[3] = weights;
    o[0] = copy[2];
    o[1] = total(weights);
    float later[3];
    later = weights;
    o[2] = later[1];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_array_of_numbers_is_copied_from_a_block(tmp_path, target):
    # An array element starts a register: 1, 5 and 9.
    assert _values(tmp_path, ARRAYS, target, [0.0] * 3) == [9.0, 951.0, 5.0]


def test_an_array_read_by_element_keeps_its_declaration(tmp_path):
    path = tmp_path / "k.hlsl"
    path.write_text(
        "cbuffer Weights : register(b0) { float weights[3]; };\n"
        "RWStructuredBuffer<float> o : register(u1);\n"
        "[numthreads(1, 1, 1)] void main() { o[0] = weights[2]; }\n"
    )
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "_Weights.weights[2].value" in code, code
    if validators.available("wgsl"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log


THIN = """
struct Part { row_major float1x4 a; float1x3 b; float k; };
cbuffer C : register(b0) {
    row_major float1x4 r; float1x3 c; float3x1 d; row_major float3x1 e; float f; Part p;
};
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    o[0] = r[0][3];
    o[1] = c[0][2];
    o[2] = d[2][0];
    o[3] = e[2][0];
    o[4] = f;
    o[5] = p.a[0][1];
    o[6] = p.b[0][1];
    o[7] = p.k;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_matrices_of_one_row_or_column(tmp_path, target):
    # ``c`` and ``e`` have a register for each component, ``f`` lies behind the last one of ``e``.
    want = [4.0, 13.0, 16.0, 25.0, 26.0, 30.0, 37.0, 42.0]
    assert _values(tmp_path, THIN, target, [0.0] * 8) == want
