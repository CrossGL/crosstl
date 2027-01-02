"""Vector widths in CrossGL geometric built-ins are independent of the target."""

import struct

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values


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
        ("length(mat2(1.0))", 1, "a scalar or vector"),
        ("normalize(transpose(mat3(1.0)))", 1, "a scalar or vector"),
        ("dot(mat2(1.0), mat2(1.0))", 1, "a scalar or vector"),
        ("dot(v, mat3(1.0))", 2, "3 components"),
        ("distance(v.x, mat2(1.0))", 2, "a scalar or vector"),
        ("reflect(v, 0.5)", 2, "3 components"),
        ("reflect(v.x, v)", 2, "a scalar"),
        ("refract(v, v.x, 0.5)", 2, "3 components"),
        ("reflect(mat2(1.0), v)", 1, "a scalar or vector"),
        ("refract(v, mat3(1.0), 0.5)", 2, "3 components"),
        ("refract(v, v, mat2(1.0))", 3, "a scalar"),
        ("faceforward(v, v, mat3(1.0) * mat3(1.0))", 3, "3 components"),
        ("dot(vec2(2.0), vec3(3.0))", 2, "2 components"),
        ("distance(u, v)", 2, "2 components"),
        ("cross(v, v.xy)", 2, "3 components"),
        ("cross(u, v.xy)", 1, "3 or 4 components"),
        ("cross(vec2(1.0), vec2(2.0))", 1, "3 or 4 components"),
        ("cross(u + v.xy, u)", 1, "3 or 4 components"),
        ("cross(1.0, v)", 1, "3 or 4 components"),
        ("cross(vec4(v, 1.0), v.x)", 2, "4 components"),
        ("cross(v, results[i])", 2, "3 components"),
        ("cross(v.x + v.z, v)", 1, "3 or 4 components"),
        ("cross(v, dot(v, v))", 2, "3 components"),
        ("cross(mat3(1.0), v)", 1, "3 or 4 components"),
        ("cross(v, transpose(mat3(1.0)))", 2, "3 components"),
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
        ("results[i] = length(normalize(mat3(1.0) * v));", ""),
        ("results[i] = length(mat3(1.0)[0]);", ""),
        ("let f = faceforward(v, -1.0, 1.0);", ""),
        ("results[i] = reflect(v.x, v.y) + refract(v.y, v.z, 0.5);", ""),
        ("results[i] = dot(v, 0.5) + distance(v.x, v);", ""),
        (
            "results[i] = length(mat2(1.0));",
            "float length(mat2 m) { return m[0].x; }",
        ),
        ("results[i] = dot(u, v.xy) + distance(v, inputVectors[i]);", ""),
        (
            "let c = cross(v,v); let r = reflect(v,c); let t = refract(v,c,0.5); let f = faceforward(v,r,t);",
            "",
        ),
        ("results[i] = dot(u,v);", "float dot(vec2 x, vec3 y) { return x.x * y.z; }"),
        (
            "results[i] = cross(u,u);",
            "float cross(vec2 x, vec2 y) { return x.x * y.y; }",
        ),
        (
            "results[i] = cross(v, 2.0);",
            "float cross(vec3 x, float y) { return x.z * y; }",
        ),
        (
            "results[i] = cross(mat3(1.0), v);",
            "float cross(mat3 x, vec3 y) { return x[0].x * y.x; }",
        ),
        ("results[i] = cross(mat3(1.0) * v, v).x;", ""),
        (
            "results[i] = refract(v,u,v);",
            "float refract(vec3 x, vec2 y, vec3 z) { return x.x+y.x+z.x; }",
        ),
        ("{ vec2 v = vec2(1.0); results[i] = dot(u, v); } results[i] = dot(v, v);", ""),
    ],
)
def test_matching_and_overloaded_geometric_calls(body, helpers):
    crosstl.check(shader(body, helpers))


CROSS_FOUR = """shader Directions {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* inputs;
        buffer vec4* results;
        void main() {
            uint i = 0u;
            results[0] = cross(inputs[i++], inputs[1]);
            results[1] = cross(cross(inputs[0], inputs[1]), inputs[0]);
            results[2] = vec4(float(i));
        }
    }
}"""


@pytest.mark.parametrize(
    "target,kind",
    [(target, "f") for target in VALUE_TARGETS]
    + [(target, "d") for target in VALUE_TARGETS if target != "wgsl"],
)
def test_four_lane_cross_uses_xyz_once_and_clears_w(tmp_path, target, kind):
    source = CROSS_FOUR
    if kind == "d":
        source = source.replace("vec4", "dvec4").replace("float(i)", "double(i)")
    assert crosstl.check(source) is None
    inputs = [2, 3, 5, 17, -1, 7, 2, 91]
    buffers = [(kind, inputs), (kind, [123] * 16)]
    original, results = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=".cgl"
    )
    assert original == inputs
    expected = [-29, -9, 17, 0, -96, 179, -69, 0] + [1] * 4 + [123] * 4
    # The sign of zero is significant in the fourth component.
    assert struct.pack("16" + kind, *results) == struct.pack("16" + kind, *expected)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_user_cross_keeps_all_four_components(tmp_path, target):
    source = CROSS_FOUR.replace(
        "    compute {",
        "    vec4 cross(vec4 a, vec4 b) { return a + b; }\n    compute {",
    )
    inputs = [2, 3, 5, 17, -1, 7, 2, 91]
    original, results = kernel_values(
        tmp_path, source, target, [("f", inputs), ("f", [123] * 16)], 1, suffix=".cgl"
    )
    assert original == inputs
    assert results == [1, 10, 7, 108, 3, 13, 12, 125] + [1] * 4 + [123] * 4
