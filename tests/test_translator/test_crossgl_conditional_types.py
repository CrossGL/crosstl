"""CrossGL cannot silently pick a width from incompatible conditional operands."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_crossgl_check import program


@pytest.mark.parametrize(
    "body, source_type, target_type",
    [
        ("vec3 r = i > 0u ? vec2(1.0) : vec3(1.0);", "vec3", "vec2"),
        ("outp[i] = i > 0u ? outp[i] : vec2(0.0);", "vec2", "vec3"),
        ("let r = i == 0u ? vec4(0.0).xy : vec3(1.0);", "vec3", "vec2"),
        ("let r = i == 0u ? pick() : vec2(1.0) + vec2(2.0);", "vec2", "vec3"),
        ("let r = i == 0u ? pick() : (i == 1u ? vec2(1.0) : pick());", "vec3", "vec2"),
        ("let r = i == 0u ? mat2(1.0) : mat3(1.0);", "mat3", "mat2"),
        ("let r = i == 0u ? vec2(1.0) : mat2(1.0);", "mat2", "vec2"),
    ],
)
def test_incompatible_branches_stop_before_codegen(
    body, source_type, target_type, tmp_path, monkeypatch
):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("incompatible conditional reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    source = program(body, "vec3 pick() { return vec3(1.0); }")
    path = tmp_path / "conditional.cgl"
    path.write_text(source, encoding="utf-8")
    for target in (
        None,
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
        with pytest.raises(TranslationDiagnostic) as refusal:
            if target is None:
                crosstl.check(source)
            else:
                crosstl.translate(path, backend=target, format_output=False)
        error = refusal.value
        assert (
            error.project_diagnostic_code
            == "project.translate.crossgl-invalid-conversion"
        ), target
        assert (error.source_type, error.target_type) == (
            source_type,
            target_type,
        ), target
        assert "conditional" in str(error)


@pytest.mark.parametrize(
    "body",
    [
        "outp[i] = i == 0u ? vec3(1.0) : 0.0;",
        "outp[i] = i == 0u ? 0.0 : vec3(1.0);",
        "outp[i] = i == 0u ? vec3(1.0) : vec3(vec2(0.0), 2.0);",
        "let m = i == 0u ? mat2(1.0) : mat2(0.0);",
        "outp[i] = i == 0u ? mat3(1.0) * outp[i] : vec3(1.0);",
    ],
)
def test_matching_shapes_and_broadcasts(body):
    crosstl.check(program(body))
