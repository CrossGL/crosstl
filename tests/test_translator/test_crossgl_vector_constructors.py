"""A vector constructor may consume part of the last argument, but cannot ignore a whole argument."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic

from .test_crossgl_check import program


@pytest.mark.parametrize(
    "expression, width, unused",
    [
        ("vec3(fin[i], 2.0, 3.0, 4.0)", 3, 4),
        ("vec2<float>(1.0, 2.0, 3.0)", 2, 3),
        ("float2(1.0, 2.0, 3.0)", 2, 3),
        ("vec3(outp[i], fin[i++])", 3, 2),
        ("vec3(1.0, outp[i].xy, 2.0)", 3, 3),
        ("vec2(outp[i].xy + vec2(1.0), fin[i], fin[i])", 2, 2),
        ("ivec4(ivec2(1), ivec2(2), 3)", 4, 3),
        ("uvec2(uvec3(1u), 2u)", 2, 2),
        ("vec4(vec2(1.0), outp[i], 4.0)", 4, 3),
        ("vec3(pair(fin[i]), 1.0, fin[i])", 3, 3),
    ],
)
def test_unused_vector_constructor_argument_before_codegen(
    tmp_path, monkeypatch, expression, width, unused
):
    from crosstl import _crosstl

    def fail(*args, **kwargs):
        pytest.fail("unused constructor argument reached a shader generator")

    source = program(
        f"let result = {expression};",
        "vec2 pair(float value) { return vec2(value); }",
    )
    path = tmp_path / "unused.cgl"
    path.write_text(source)
    monkeypatch.setattr(_crosstl, "_generate_target_code", fail)
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(source)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-extra-constructor-argument"
    )
    assert error.value.vector_width == width
    assert error.value.argument_position == unused
    assert f"argument {unused}" in str(error.value)
    for backend in crosstl.supported_backends():
        with pytest.raises(type(error.value)) as translated:
            crosstl.translate(path, backend=backend, format_output=False)
        assert translated.value.vector_width == width
        assert translated.value.argument_position == unused


@pytest.mark.parametrize(
    "expression",
    [
        "vec3()",
        "vec3(fin[i])",
        "vec3(1.0, 2.0, fin[i])",
        "vec2(outp[i])",
        "vec3(fin[i], outp[i].xy)",
        "vec3(vec2(1.0), outp[i])",
        "vec4(outp[i], fin[i++])",
        "uvec4(uvec2(1u), 2u, 3u)",
        "ivec2(ivec3(2))",
        "vec4(outp[i].xy + vec2(1.0), vec2(1.0))",
    ],
)
def test_vector_constructors_only_use_components_they_need(expression):
    assert crosstl.check(program(f"let value = {expression};")) is None


def test_user_function_named_like_a_vector_keeps_its_own_signature():
    source = program(
        "let value = float2(1.0, 2.0, 3.0);",
        "float float2(float x, float y, float z) { return x + y + z; }",
    )
    assert crosstl.check(source) is None
