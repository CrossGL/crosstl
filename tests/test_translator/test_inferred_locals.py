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
