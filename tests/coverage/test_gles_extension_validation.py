"""GLSL ES driver validation for specific extensions absent from glslang."""

import json
from dataclasses import replace

import pytest

from tools.coverage import gles_extensions, linking, probes, report, runner, validators

from .construct_grammar import construct_feature

_CLIP = "GL_EXT_clip_cull_distance"
_VIEWPORT = "GL_OES_viewport_array"
_CONTEXT = "opengles-llvmpipe"


def _missing(extension):
    return f"ERROR: 0:2: '#extension' : extension not supported: {extension}"


def _reject_extension(monkeypatch, extension):
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(
        runner,
        "_validated",
        lambda *args: validators.Verdict(False, _missing(extension)),
    )


def _driver(monkeypatch, extension, native="linked", translated="linked"):
    jobs = []

    def link(api, requests, root):
        assert api == "opengles"
        (job,) = requests
        jobs.append(job)
        if not extension:
            return {}, ""
        return {
            0: {
                "version": "OpenGL ES 3.2 Mesa 25",
                "extension": extension,
                "native": {"status": native, "log": "native error"},
                "translated": {"status": translated, "log": "translation error"},
            }
        }, _CONTEXT

    monkeypatch.setattr(linking, "_link_chunk", link)
    return jobs


@pytest.mark.parametrize(
    "name,extension",
    [("clip-distance", _CLIP), ("cull-distance", _CLIP), ("viewport-index", _VIEWPORT)],
)
@pytest.mark.parametrize("run", [runner.run_input, runner.run_output])
def test_both_sources_must_link_with_the_extension_and_the_driver_is_reported(
    monkeypatch, name, extension, run
):
    _reject_extension(monkeypatch, extension)
    jobs = _driver(monkeypatch, extension)
    feature = construct_feature("gles", name)
    result = run(feature, "gles")
    assert result.outcome == "supported", result.detail
    assert result.linked == _CONTEXT
    assert len(jobs) == 1 and jobs[0]["extension"] == extension
    native, translated = jobs[0]["sources"]
    assert native == probes.build(feature, "gles").source
    assert f"#extension {extension} : require" in translated
    data = report.build([result], ["gles"], [result.direction])
    (item,) = data["backends"][0]["features"]
    assert item["validator"] == "opengles-llvmpipe (OpenGL ES 3.2 Mesa 25)"
    assert _missing(extension) in item["detail"]


@pytest.mark.parametrize(
    "extension,native", [(None, "linked"), (_VIEWPORT, "linked"), (_CLIP, "rejected")]
)
def test_missing_driver_extension_or_invalid_original_stays_untested(
    monkeypatch, extension, native
):
    _reject_extension(monkeypatch, _CLIP)
    _driver(monkeypatch, extension, native=native)
    result = runner.run_output(construct_feature("gles", "clip-distance"), "gles")
    assert result.outcome == "untested"
    assert _missing(_CLIP) in result.detail
    assert not result.linked


def test_an_unrelated_glslang_error_or_backend_cannot_use_the_driver():
    feature = construct_feature("gles", "clip-distance")
    for diagnostic in (
        "ERROR: 0:8: syntax error",
        _missing(_VIEWPORT),
        _missing(_CLIP) + "_other",
    ):
        assert not gles_extensions.retry(feature, "gles", diagnostic)
    for backend in ("webgl", "glsl"):
        assert not gles_extensions.retry(feature, backend, _missing(_CLIP))
    for other in (
        replace(feature, target="vulkan"),
        replace(feature, stage="fragment"),
    ):
        assert not gles_extensions.retry(other, "gles", _missing(_CLIP))


def test_a_driver_cannot_hide_other_glslang_diagnostics(monkeypatch):
    monkeypatch.setattr(validators, "available", lambda *args: True)
    diagnostics = iter([_missing(_CLIP), "ERROR: 0:7: syntax error"])
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(False, next(diagnostics))
    )
    _driver(monkeypatch, _CLIP)
    result = runner.run_output(construct_feature("gles", "clip-distance"), "gles")
    assert result.outcome == "wrong"
    assert "syntax error" in result.detail and _missing(_CLIP) in result.detail


def test_dropping_the_operation_fails_even_when_the_program_links(monkeypatch):
    _reject_extension(monkeypatch, _CLIP)
    _driver(monkeypatch, _CLIP)
    feature = construct_feature("gles", "clip-distance")
    native = probes.build(feature, "gles").source
    declaration = "out float gl_ClipDistance[1];\nvoid main()"
    missing = native.replace("void main()", declaration).replace(
        "gl_ClipDistance[0] =", "// gl_ClipDistance[0] ="
    )
    monkeypatch.setattr(runner, "translate", lambda *args: missing)
    result = runner.run_output(feature, "gles")
    assert result.outcome == "wrong"
    assert "lost gl_ClipDistance" in result.detail


def test_worker_checks_the_exact_extension_before_compiling(monkeypatch, tmp_path):
    class Context:
        def identity(self, api):
            return _CONTEXT

        def glGetString(self, name):
            assert name == linking._GL_EXTENSIONS
            return b"GL_EXT_clip_cull_distance_other GL_OES_viewport_array"

    monkeypatch.setattr(linking, "_Context", lambda *args: Context())
    request, answers = tmp_path / "request", tmp_path / "answers"
    request.write_text(
        json.dumps({"api": "opengles", "jobs": [{"id": 3, "extension": _CLIP}]})
    )
    assert linking._serve(request, answers) == 0
    assert json.loads(answers.read_text().splitlines()[1]) == {"id": 3}


def test_real_driver_rejects_a_malformed_program_after_an_unsupported_directive(
    monkeypatch,
):
    _reject_extension(monkeypatch, _CLIP)
    feature = construct_feature("gles", "clip-distance")
    native = probes.build(feature, "gles").source
    monkeypatch.setattr(
        runner, "translate", lambda *args: native.replace("position.x;", "position.;")
    )
    result = runner.run_output(feature, "gles")
    if result.outcome == "untested":
        pytest.skip("requires an ES 3.2 driver with GL_EXT_clip_cull_distance")
    assert result.outcome == "wrong"
    assert linking.DRIVER in result.detail
    assert _missing(_CLIP) in result.detail
