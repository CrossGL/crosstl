"""Vector widths in CrossGL geometric built-ins are independent of the target."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def shader(body, helpers=""):
    return f"""shader Geometry {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer vec3* inputVectors;
            buffer float* results;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                vec3 v = inputVectors[i];
                vec2 u = v.xy;
                {body}
            }}
        }}
    }}"""


@pytest.mark.parametrize(
    "expression,position,expected",
    [
        ("dot(vec2(2.0), vec3(3.0))", 2, "2 components"),
        ("distance(u, v)", 2, "2 components"),
        ("cross(v, v.xy)", 2, "3 components"),
        ("reflect(v, vec4(v, 1.0))", 2, "3 components"),
        ("refract(u, v, 0.5)", 2, "2 components"),
        ("refract(v, v, vec2(0.5))", 3, "a scalar"),
        ("faceforward(v, v, u)", 3, "3 components"),
        ("dot(inputVectors[i], u)", 2, "3 components"),
    ],
)
def test_builtins_reject_lost_components_before_codegen(
    tmp_path, monkeypatch, expression, position, expected
):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail("invalid geometric call reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    source = shader(f"let r = {expression};")
    path = tmp_path / "invalid.cgl"
    path.write_text(source)
    with pytest.raises(TranslationDiagnostic, match=expected) as error:
        crosstl.check(source)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-argument"
    )
    assert error.value.argument_position == position
    assert error.value.function_name == expression.split("(")[0]
    for backend in crosstl.supported_backends():
        with pytest.raises(TranslationDiagnostic, match=expected) as translated:
            crosstl.translate(path, backend=backend, format_output=False)
        assert (
            translated.value.project_diagnostic_code
            == error.value.project_diagnostic_code
        )
        assert translated.value.argument_position == position


@pytest.mark.parametrize(
    "body,helpers",
    [
        ("results[i] = dot(u, v.xy) + distance(v, inputVectors[i]);", ""),
        (
            "let c = cross(v,v); let r = reflect(v,c); let t = refract(v,c,0.5); let f = faceforward(v,r,t);",
            "",
        ),
        ("results[i] = dot(u,v);", "float dot(vec2 x, vec3 y) { return x.x * y.z; }"),
        (
            "results[i] = refract(v,u,v);",
            "float refract(vec3 x, vec2 y, vec3 z) { return x.x+y.x+z.x; }",
        ),
        ("{ vec2 v = vec2(1.0); results[i] = dot(u, v); } results[i] = dot(v, v);", ""),
    ],
)
def test_matching_and_overloaded_geometric_calls(body, helpers):
    crosstl.check(shader(body, helpers))
