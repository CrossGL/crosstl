"""An ES hull/domain file must link the requested stage, including its body."""

from pathlib import Path

import pytest

from tools.coverage import lowering, probes, runner, validators

from .construct_grammar import construct_feature

_CONTROL = "tessellation-control"
_EVALUATION = "tessellation-evaluation"
_HEADER = """#version 320 es
precision highp float;
precision highp int;
"""
_HULL = """#if defined(GL_TESS_CONTROL_SHADER) || defined(GL_TESSELLATION_CONTROL_SHADER)
layout(vertices = 3) out;
layout(location = 0) out vec4 control[3];
void main() {
    control[gl_InvocationID] = vec4(1.0);
}
#endif
"""
_DOMAIN = """#if defined(GL_TESS_EVALUATION_SHADER) || defined(GL_TESSELLATION_EVALUATION_SHADER)
layout(triangles, equal_spacing, ccw) in;
layout(location = 0) in vec4 control[];
void main() {
    gl_Position = control[0] * gl_TessCoord.x;
}
#endif
"""


def test_the_raw_program_is_checked_before_selecting_the_requested_stage(
    monkeypatch, tmp_path
):
    original = _HEADER + _HULL + _DOMAIN
    seen = []

    def compile_source(command, folder):
        seen.append((command, Path(folder, command[-1]).read_text()))
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "run", compile_source)
    assert validators.validate("gles", original, _EVALUATION).accepted
    raw, selected = seen
    assert raw[1] == original and "-l" not in raw[0]
    assert "-l" in selected[0] and selected[0][-1].endswith(".tese")
    assert not any(arg.startswith("-DGL_") for arg in selected[0])
    assert selected[1].startswith(_HEADER)
    assert "gl_TessCoord" in selected[1] and "gl_InvocationID" not in selected[1]
    for source, stage in (
        (original, "fragment"),
        (original.replace("320 es", "460"), _EVALUATION),
        (_HEADER + "void main() {}\n", _CONTROL),
    ):
        assert validators.gles_patch_source(source, stage, str(tmp_path)) == (
            source,
            None,
        )
    assert len(seen) == 2


@pytest.mark.skipif(not validators.available("gles"), reason="needs glslangValidator")
@pytest.mark.parametrize(
    "stage,body",
    [
        (_CONTROL, _DOMAIN),
        (_EVALUATION, _HULL),
        (_EVALUATION, _HULL + _DOMAIN.replace("void main()", "void helper()")),
        (_EVALUATION, _HULL + _DOMAIN.replace("control[0]", "absent[0]")),
        (_CONTROL, _HULL.replace("vec4(1.0)", "absent") + _DOMAIN),
        (_EVALUATION, _HULL + _DOMAIN.removesuffix("#endif\n")),
        (_EVALUATION, _HULL.replace("TESS_CONTROL", "TESS_EVALUATION")),
    ],
)
def test_reject_missing_inactive_and_invalid_entry_points(stage, body):
    source = _HEADER + body
    verdict = validators.validate("gles", source, stage)
    assert not verdict.accepted and not verdict.timed_out
    if lowering.can_lower("glsl"):
        assembly, error = lowering.lower("glsl", source, stage=stage)
        assert error and not assembly


@pytest.mark.skipif(
    not lowering.can_lower("glsl"), reason="needs glslang and spirv-dis"
)
@pytest.mark.parametrize("language", ["hlsl", "slang"])
def test_generated_es_pipeline_links_both_stages_separately(language):
    feature = construct_feature(language, "tessellation-domain-quads")
    probe = probes.build(feature, language)
    source = runner.translate(
        probe.source,
        probe.suffix,
        runner.OUTPUT_BACKENDS["gles"],
        runner.INPUT_BACKENDS[language],
        **runner.probe_options(feature),
    )
    assert source.startswith("#version 320 es")
    for stage, expected in (
        (_CONTROL, "TessellationControl"),
        (_EVALUATION, "TessellationEvaluation"),
    ):
        verdict = validators.validate("gles", source, stage)
        assert verdict.accepted, verdict.log
        assembly, error = lowering.lower("glsl", source, stage=stage)
        assert not error and assembly.count("OpEntryPoint") == 1
        assert "OpEntryPoint " + expected + " " in assembly
