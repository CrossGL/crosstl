"""A ``let`` or ``auto`` local has the type of its initializer in every pass, not only in the generators."""

from __future__ import annotations

import pytest

import crosstl

SHADER = """shader Probe {{
    compute {{
        layout(local_size_x = 1) in;
        buffer uint* o;
        void main() {{
            let a = vec3(1.0, float(gl_GlobalInvocationID.x), 2.0);
            {body}
        }}
    }}
}}
"""

MATRIX = """shader Probe {
    compute {
        layout(local_size_x = 1) in;
        mat3 same(mat3 m) { return m; }
        void main(StructuredBuffer<float> values @binding(0), RWStructuredBuffer<float> o @binding(1)) {
            mat3 m = mat3(2.0);
            let s = values[0];
            o[0] = same(m / (s - 0.8))[0][0];
        }
    }
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["wgsl", "metal", "opengl", "directx", "slang"])
def test_reduction_of_a_vector_test_is_kept(tmp_path, target):
    body = (
        "bool b = all(isfinite(a)); bool c = any(isnan(a)); o[0] = uint(b) + uint(c);"
    )
    code = _translate(tmp_path, SHADER.format(body=body), target)
    assert " = all(" in code
    assert " = any(" in code


@pytest.mark.parametrize(
    "target, declaration",
    [
        ("wgsl", "var d: vec3<bool> ="),
        ("metal", "bool3 d ="),
        ("opengl", "bvec3 d ="),
        ("directx", "bool3 d ="),
        ("slang", "bool3 d ="),
    ],
)
def test_comparison_of_vectors_is_a_boolean_vector(tmp_path, target, declaration):
    body = "let d = a < vec3(2.0); o[0] = uint(all(d));"
    code = _translate(tmp_path, SHADER.format(body=body), target)
    assert declaration in code


def test_comparison_of_an_unknown_operand_is_not_called_a_scalar(tmp_path):
    body = "mat2 m = mat2(a.x); let d = m * m; bool e = all(isfinite(d[0])); o[0] = uint(e);"
    code = _translate(tmp_path, SHADER.format(body=body), "metal")
    assert "all(isfinite(d[0]))" in code


def test_spirv_reads_an_element_of_a_buffer_parameter(tmp_path):
    code = _translate(tmp_path, MATRIX, "vulkan")
    assert "OpFSub %" in code and "OpFDiv %" in code


def test_crossgl_output_keeps_the_declaration(tmp_path):
    source = SHADER.format(body="let d = a.x; o[0] = uint(d);")
    assert "let d" in _translate(tmp_path, source, "crossgl")


@pytest.mark.parametrize(
    "call, declared",
    [
        ("reflect(-a, a)", "vec3<f32>"),
        ("normalize(cross(a, a.yzx))", "vec3<f32>"),
        ("refract(a, a, 0.5)", "vec3<f32>"),
        ("faceforward(a, a, a)", "vec3<f32>"),
        ("lessThan(a, a.yzx)", "vec3<bool>"),
        ("not(isnan(a))", "vec3<bool>"),
        ("packHalf2x16(a.xy)", "u32"),
        ("unpackUnorm4x8(7u)", "vec4<f32>"),
        ("bitfieldExtract(5, 1, 2)", "i32"),
        ("determinant(mat3(a.x))", "f32"),
        ("determinant(m)", "f32"),
        ("normalize(m * a)", "vec3<f32>"),
    ],
)
def test_result_of_a_builtin_function(tmp_path, call, declared):
    source = SHADER.format(body=f"mat3 m = mat3(a.x); let d = {call};")
    assert f"var d: {declared} =" in _translate(tmp_path, source, "wgsl")


def test_a_function_named_like_a_builtin_keeps_its_own_type(tmp_path):
    source = SHADER.format(body="let d = cross(a);").replace(
        "    compute {", "    int cross(vec3 v) { return 1; }\n    compute {", 1
    )
    assert "d: i32 =" in _translate(tmp_path, source, "wgsl")
