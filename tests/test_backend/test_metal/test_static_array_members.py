"""Arrays that a Metal structure declares as static constants, as MLX's Winograd transforms do."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def translate(tmp_path, source, target="metal"):
    shader = tmp_path / "kernels.metal"
    shader.write_text(HEADER + source)
    code = crosstl.translate(str(shader), target, format_output=False)
    return re.sub(r"\s+", " ", code)


STRUCT = """
struct Table {
    static constant constexpr const int HALF = 1;
    static constant constexpr const int SIZE = HALF * 2;
    static constant constexpr const float rows[SIZE][SIZE] = {{1.0f, HALF}, {0.5f, 2.0f}};
    static constant constexpr const float line[SIZE] = {3.0f, 4.0f};
    float scale;
    float at(uint i) const { return line[i] * scale; }
    static float first(uint i) { return rows[0][i]; }
};
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    BODY
}
"""


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "vulkan", "wgsl"])
def test_a_static_array_is_a_constant_of_the_program(tmp_path, target):
    code = translate(
        tmp_path,
        STRUCT.replace(
            "BODY",
            "using T = Table; out[i] = T::rows[i % 2][1] + Table::line[i % T::SIZE];",
        ),
        target,
    )
    if target == "metal":
        assert (
            "constant float Table_rows[2][2] = {{1.0, 1}, {0.5, 2.0}};" in code
            or "constant float Table_rows[2][2] = {{1.0, 1.0}, {0.5, 2.0}};" in code
        )
        assert "Table_rows[i % 2][1] + Table_line[i % 2]" in code


def test_member_functions_and_objects_read_the_array(tmp_path):
    code = translate(
        tmp_path,
        STRUCT.replace(
            "BODY",
            "Table table = {2.0f}; out[i] = table.at(i % 2) + Table::first(i % 2) + table.line[1];",
        ),
    )
    assert "return Table_line[i] *" in code
    assert "return Table_rows[0][i];" in code
    assert "+ Table_line[1]" in code


def test_the_arrays_of_an_explicit_specialization(tmp_path):
    code = translate(
        tmp_path,
        """
        template <int M, int R> struct Transforms {};
        template <> struct Transforms<6, 3> {
            static constant constexpr const int SIZE = 2;
            static constant constexpr const float in[SIZE][SIZE] = {{1.0f, 0.0f}, {0.5f}};
        };
        template <> struct Transforms<4, 3> {
            static constant constexpr const int SIZE = 1;
            static constant constexpr const float in[SIZE][SIZE] = {{7.0f}};
        };
        constant constexpr const float Transforms<6, 3>::in[2][2];
        template <typename T, int M = 6, int R = 3>
        kernel void k(device T* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            using WT = Transforms<M, R>;
            for (int c = 0; c < WT::SIZE; c++) out[i] += WT::in[c][i % WT::SIZE];
        }
        template [[host_name("k6")]] kernel void k<float>(device float*, uint);
        template [[host_name("k4")]] kernel void k<float, 4>(device float*, uint);
        """,
    )
    six = re.search(
        r"constant float (\w+)\[2\]\[2\] = \{\{1.0, 0.0\}, \{0.5\}\};", code
    )
    four = re.search(r"constant float (\w+)\[1\]\[1\] = \{\{7.0\}\};", code)
    assert f"{six.group(1)}[c][i % 2]" in code
    assert f"{four.group(1)}[c][i % 1]" in code
    assert code.count("[2][2]") == 1


def test_a_static_extent_survives_a_qualified_read(tmp_path):
    code = translate(
        tmp_path,
        """
        struct Weights {
            static constexpr constant int width = 3;
            static constexpr constant float data[width] = {1, 2, 3};
            static int size() { return width; }
        };
        kernel void read(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            out[i] = Weights::data[i % Weights::width];
        }
        """,
    )
    assert "constant float Weights_data[3]" in code
    assert "Weights_data[i % 3]" in code
