"""WGSL output gives an array brace list its declared element type and size (#3677, #3706, #3707).

A list used to be written as ``array(...)``, which takes its type from the values in it. naga rejects the declaration
when that is another type: ``array<i32, 2>`` for an ``int`` value in a ``float`` array, a shorter array for a short
list whose size is a named constant, and an abstract element type for a nested list of literals.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_codegen import WGSLAggregateInitializerError

PROGRAM = textwrap.dedent("""
    shader Probe {
        const int COUNT = 3;
        const int K0 = 1;
        %s
        buffer float* values;
        compute {
            layout(local_size_x = 1) in;
            void main() {
                uint i = gl_GlobalInvocationID.x;
                float x = values[i];
                int k = int(i);
                %s
            }
        }
    }
""")


def translate(tmp_path, body, declarations=""):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % (declarations, body))
    output = crosstl.translate(str(path), backend="wgsl", format_output=False)
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(output)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
    return output


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("float a[2] = {k, 1.0};", "array<f32, 2>(f32(k), 1.0)"),
        ("float a[2] = float[2](K0, 2.0);", "array<f32, 2>(f32(K0), 2.0)"),
        ("float a[COUNT] = {x, k, 1.0};", "array<f32, 3>(x, f32(k), 1.0)"),
        ("float a[] = {x, k};", "array<f32, 2>(x, f32(k))"),
        ("uint a[2] = {k, 2u};", "array<u32, 2>(u32(k), 2u)"),
        ("uint a[2] = {-1, 2};", "array<u32, 2>(u32(-1i), u32(2))"),
        ("uint a[2] = uint[2](-1, 2);", "array<u32, 2>(u32(-1i), u32(2))"),
        ("int a[2] = {x, 1};", "array<i32, 2>(i32(x), 1)"),
        (
            "vec2 a[2] = {ivec2(k), vec2(x)};",
            "array<vec2<f32>, 2>(vec2<f32>(vec2<i32>(k)), vec2<f32>(x))",
        ),
    ],
)
def test_elements_are_converted_to_the_element_type(tmp_path, declaration, expected):
    value = "a[1].x" if declaration.startswith("vec2") else "float(a[1])"
    output = translate(tmp_path, f"{declaration}\n values[i] = {value};")
    assert f" = {expected};" in output


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("float a[COUNT] = {x, 1.0};", "array<f32, 3>(x, 1.0, f32())"),
        ("float a[COUNT - 1] = {x};", "array<f32, 2>(x, f32())"),
    ],
)
def test_short_list_of_a_constant_size_is_zero_filled(tmp_path, declaration, expected):
    output = translate(tmp_path, f"{declaration}\n values[i] = a[1];")
    assert f" = {expected};" in output


@pytest.mark.parametrize("size", ["2", "COUNT", "COUNT - 1"])
def test_empty_list_is_the_zero_value(tmp_path, size):
    translate(tmp_path, f"float a[{size}] = {{}};\n values[i] = a[1];")


@pytest.mark.parametrize(
    "declaration, expected",
    [
        (
            "float a[2][1] = {{x}, {2.0}};",
            "array<array<f32, 1>, 2>(array<f32, 1>(x), array<f32, 1>(2.0))",
        ),
        (
            "float a[2][2] = {{x}, {2.0, 3.0}};",
            "array<array<f32, 2>, 2>(array<f32, 2>(x, f32()), array<f32, 2>(2.0, 3.0))",
        ),
        (
            "float a[3][1] = {{x}, {2.0}};",
            "array<array<f32, 1>, 3>(array<f32, 1>(x), array<f32, 1>(2.0), array<f32, 1>())",
        ),
        (
            "float a[2][1] = {{k}, {2.0}};",
            "array<array<f32, 1>, 2>(array<f32, 1>(f32(k)), array<f32, 1>(2.0))",
        ),
    ],
)
def test_nested_lists_are_written_with_their_array_type(
    tmp_path, declaration, expected
):
    output = translate(tmp_path, f"{declaration}\n values[i] = a[1][0];")
    assert f" = {expected};" in output


def test_nested_lists_of_vectors(tmp_path):
    output = translate(
        tmp_path, "vec2 a[2][1] = {{{1.0, 2.0}}, {{3.0, x}}};\n values[i] = a[1][0].y;"
    )
    assert (
        " = array<array<vec2<f32>, 1>, 2>(array<vec2<f32>, 1>(vec2<f32>(1.0, 2.0)), "
        "array<vec2<f32>, 1>(vec2<f32>(3.0, x)));" in output
    )


def test_nested_shader_scope_list(tmp_path):
    output = translate(
        tmp_path, "values[i] = G[1][0];", "const float G[2][1] = {{1.0}, {K0}};"
    )
    assert (
        "const G: array<array<f32, 1>, 2> = "
        "array<array<f32, 1>, 2>(array<f32, 1>(1.0), array<f32, 1>(f32(K0)));" in output
    )


@pytest.mark.parametrize(
    "declaration, array_type, size, count",
    [
        ("float a[2][1] = {{x, 1.0}, {2.0}};", "array<f32, 1>", 1, 2),
        ("float a[COUNT - 2] = {x, 1.0};", r"array<f32, \(COUNT - 2\)>", 1, 2),
    ],
)
def test_long_list_is_refused(tmp_path, declaration, array_type, size, count):
    with pytest.raises(
        WGSLAggregateInitializerError,
        match=f"'{array_type}' expects at most {size} elements, got {count}",
    ):
        translate(tmp_path, declaration)


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("float a[2] = {x, 1.0};", "array(x, 1.0)"),
        ("float a[COUNT] = {x, 1.0, 2.0};", "array(x, 1.0, 2.0)"),
        ("float a[2] = {1, 2};", "array(1, 2)"),
        ("int a[2] = {k, 1};", "array(k, 1)"),
    ],
)
def test_full_list_of_the_element_type_is_unchanged(tmp_path, declaration, expected):
    output = translate(tmp_path, f"{declaration}\n values[i] = float(a[1]);")
    assert f" = {expected};" in output
