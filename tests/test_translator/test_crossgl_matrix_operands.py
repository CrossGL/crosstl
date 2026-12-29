"""Check matrix dimensions in the source before an emitter chooses its layout."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def shader(body, globals_=""):
    return f"""shader Products {{
        {globals_}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* dst;
            void main() {{
                mat2x3 m = mat2x3(1.0);
                vec2 u = vec2(1.0);
                vec3 v = vec3(1.0);
                {body}
            }}
        }}
    }}"""


@pytest.mark.parametrize(
    "body,left,op,right",
    [
        ("m *= m;", "mat2x3", "*=", "mat2x3"),
        ("m *= mat3x2(1.0);", "mat2x3", "*=", "mat3x2"),
        ("v *= m;", "vec3", "*=", "mat2x3"),
        ("m *= u;", "mat2x3", "*=", "vec2"),
        ("m += mat2(1.0);", "mat2x3", "+=", "mat2"),
        ("mat2x3 matrices[2]; dst[0] = (matrices[0] * v).x;", "mat2x3", "*", "vec3"),
        ("dst[0] = (m * (m * u)).x;", "mat2x3", "*", "vec3"),
        ("dst[0] = ((v * m) * m).x;", "vec2", "*", "mat2x3"),
        ("dst[0] = (m * v).x;", "mat2x3", "*", "vec3"),
        ("vec3 x = u * m;", "vec2", "*", "mat2x3"),
        ("mat2x3 p = m * m;", "mat2x3", "*", "mat2x3"),
        ("dst[0] = (mat3(1.0) + m)[0].x;", "mat3", "+", "mat2x3"),
        ("dst[0] = (m - v)[0].x;", "mat2x3", "-", "vec3"),
        ("dst[0] = (m / mat3x2(1.0))[0].x;", "mat2x3", "/", "mat3x2"),
        ("dst[0] = ((m * mat4x2(1.0)) * u).x;", "mat4x3", "*", "vec2"),
        ("{ vec4 u = vec4(1.0); v = m * u; }", "mat2x3", "*", "vec4"),
    ],
)
def test_mismatched_operands(body, left, op, right):
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(shader(body))
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-matrix-operands"
    )
    assert (error.value.left_type, error.value.operator, error.value.right_type) == (
        left,
        op,
        right,
    )


def test_bad_product_precedes_codegen(tmp_path, monkeypatch):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail("invalid matrix product reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    source = tmp_path / "bad.cgl"
    source.write_text(shader("dst[0] = (m * v).x;"))
    for backend in (
        "cuda",
        "directx",
        "gles",
        "hip",
        "metal",
        "mojo",
        "opencl",
        "opengl",
        "rust",
        "slang",
        "vulkan",
        "webgl",
        "wgsl",
    ):
        with pytest.raises(TranslationDiagnostic) as error:
            crosstl.translate(source, backend=backend, format_output=False)
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-matrix-operands"
        ), backend


@pytest.mark.parametrize(
    "body",
    [
        "m *= mat2(1.0); m += m; m /= 2.0;",
        "u *= mat2(1.0); v *= mat3(1.0);",
        "mat2x3 matrices[2]; matrices[0] = m; v = matrices[0] * u;",
        "v = mat3(1.0) * (m * u);",
        "v = m * u; u = v * m;",
        "mat3 p = m * mat3x2(1.0); mat2 q = mat3x2(1.0) * m;",
        "vec4 x = v * (m * mat4x2(1.0));",
        "m = 2.0 * m + m / 3.0 - m;",
        "m = mat2x3(1.0) / m;",
        "{ vec2 v = u; dst[0] = (m * v).x; } u = v * m;",
        "v = m * imageLoad(img,ivec2(0));",
    ],
)
def test_valid_or_contextual_shapes(body):
    crosstl.check(shader(body, "image2D img;"))


def test_known_result_of_matrix_chain():
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(shader("u = m * u;"))
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-conversion"
    )
    assert (error.value.source_type, error.value.target_type) == ("vec3", "vec2")


def test_declared_return_shape_and_shadowing():
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(
            shader("dst[0] = (make() * v).x;", "mat2x3 make() { return mat2x3(1.0); }")
        )
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-matrix-operands"
    )
    crosstl.check(
        shader(
            "vec2 a = pick(u) * u; vec3 b = pick(v) * v;",
            "mat2 pick(vec2 a) { return mat2(1.0); } mat3 pick(vec3 b) { return mat3(1.0); }",
        )
    )


@pytest.mark.parametrize("body", ["m = m / mat2(1.0);", "m /= mat2(1.0);"])
def test_wgsl_keeps_its_matrix_division_diagnostic_before_emission(
    tmp_path, monkeypatch, body
):
    from crosstl import _crosstl
    from crosstl.translator.refusals import WGSLRefusal

    def fail(*args, **kwargs):
        pytest.fail("invalid matrix division reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    source = tmp_path / "division.cgl"
    source.write_text(shader(body))
    with pytest.raises(WGSLRefusal, match="matrix of the same type") as checked:
        crosstl.check(source.read_text(), backend="wgsl")
    with pytest.raises(WGSLRefusal) as translated:
        crosstl.translate(source, backend="wgsl")
    assert checked.value.project_diagnostic_code == "project.translate.wgsl-refused"
    assert str(checked.value) == str(translated.value)
