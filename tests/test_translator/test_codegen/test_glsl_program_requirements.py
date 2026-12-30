"""Resolve the finished GLSL program again only when its requirements can change."""

import pytest

from crosstl.translator.codegen import opengl_program_options
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.glsl_program_requirements import (
    finish_glsl_program_requirements,
)
from crosstl.translator.refusals import OpenGLRefusal


@pytest.fixture
def scans(monkeypatch):
    original = opengl_program_options.generated_program_requirements
    calls = []

    def recorded(code, *args, **kwargs):
        calls.append(code)
        return original(code, *args, **kwargs)

    monkeypatch.setattr(
        opengl_program_options, "generated_program_requirements", recorded
    )
    return calls


def _generator(version="#version 430 core"):
    generator = GLSLCodeGen()
    generator.current_glsl_version_line = version
    generator.current_glsl_stage_names = {"compute"}
    return generator


def _program(generator, body=""):
    return (
        f"{generator.current_glsl_version_line}\n"
        "layout(local_size_x = 1) in;\n"
        f"void main() {{ {body} }}\n"
    )


def test_unchanged_inputs_scan_once_each_time(scans):
    generator = _generator()
    source = _program(generator)
    for _ in range(2):
        assert finish_glsl_program_requirements(generator, source) == source
    assert scans == [source, source]


def test_check_the_raised_version_again(scans):
    generator = _generator("#version 330 core")
    source = _program(generator)
    upgraded = finish_glsl_program_requirements(generator, source)
    assert upgraded.startswith("#version 430 core\n")
    assert scans == [source, upgraded]


def test_extension_inserted_after_the_version_check(scans):
    generator = _generator()
    source = _program(generator, "int64_t n = 0l;")
    result = finish_glsl_program_requirements(generator, source)
    assert generator.GLSL_INT64_EXTENSION_LINE in result
    assert scans == [source, result]


def test_preexisting_directive_changes_the_enabled_extensions(scans):
    generator = _generator()
    source = _program(generator, "uint64_t n = 1ul;").replace(
        "layout(", generator.GLSL_INT64_EXTENSION_LINE + "\nlayout("
    )
    assert generator.GLSL_INT64_EXTENSION not in generator.current_glsl_extensions
    assert finish_glsl_program_requirements(generator, source) == source
    assert generator.GLSL_INT64_EXTENSION in generator.current_glsl_extensions
    assert scans == [source, source]
    assert finish_glsl_program_requirements(generator, source) == source
    assert scans == [source, source, source]


def test_es_precision_defaults_are_checked_once_added(scans):
    generator = _generator("#version 310 es")
    source = _program(generator, "float x = 0.0;")
    result = finish_glsl_program_requirements(generator, source)
    assert "precision highp float;" in result
    assert scans == [source, result]


def test_disabled_required_extension_is_still_refused():
    generator = _generator()
    source = _program(generator, "int64_t n = 0l;").replace(
        "layout(", f"#extension {generator.GLSL_INT64_EXTENSION} : disable\nlayout("
    )
    with pytest.raises(OpenGLRefusal, match="disables that extension"):
        finish_glsl_program_requirements(generator, source)
