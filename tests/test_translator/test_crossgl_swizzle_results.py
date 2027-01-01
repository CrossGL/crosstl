"""The width selected from a known vector result survives chained selectors."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_crossgl_vector_swizzles import shader

HELPER = "vec4 expand(vec3 p) { return vec4(p, 1.0); }"


@pytest.mark.parametrize(
    "body,code",
    [
        ("vec2 r = vec4(1.0).xyz;", "initializer-shape-mismatch"),
        ("vec2 r = vec2(1.0).xyx;", "initializer-shape-mismatch"),
        ("vec2 r = expand(point).rgba.bgr;", "initializer-shape-mismatch"),
        ("float r = vec3(1.0).xy;", "crossgl-invalid-conversion"),
        ("uv = expand(point).xyz;", "crossgl-invalid-conversion"),
        ("let r = point + vec2(1.0).xy;", "crossgl-invalid-conversion"),
        ("let r = min(uv, vec4(1.0).xyz);", "crossgl-invalid-argument"),
        ("let r = dot(uv, expand(point).xyz);", "crossgl-invalid-argument"),
        ("let r = vec4(1.0).xyz.w;", "crossgl-invalid-swizzle"),
    ],
)
def test_bad_width_is_rejected_before_generation(tmp_path, monkeypatch, body, code):
    from crosstl import _crosstl

    source = shader(body, HELPER)
    path = tmp_path / "result.cgl"
    path.write_text(source)

    def fail(*args, **kwargs):
        pytest.fail("invalid width reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(source)
    assert error.value.project_diagnostic_code == f"project.translate.{code}"
    for backend in crosstl.supported_backends():
        with pytest.raises(type(error.value)) as raised:
            crosstl.translate(path, backend=backend, format_output=False)
        assert (
            raised.value.project_diagnostic_code == error.value.project_diagnostic_code
        )


@pytest.mark.parametrize(
    "body",
    [
        "vec2 r = vec4(1.0).bg;",
        "vec3 r = vec2(1.0).xyx;",
        "vec2 r = expand(point).rgba.bg;",
        "vec2 r = min(uv, expand(point).x);",
        "float r = dot(uv, expand(point).yx);",
    ],
)
def test_matching_widths_and_broadcasts_are_valid(body):
    crosstl.check(shader(body, HELPER))


def test_component_names_on_a_returned_struct_are_fields():
    declarations = """
    struct Pair { vec2 xyz; };
    Pair pair(vec3 p) { Pair v; v.xyz = p.xy; return v; }
    """
    crosstl.check(shader("vec2 r = pair(point).xyz;", declarations))
