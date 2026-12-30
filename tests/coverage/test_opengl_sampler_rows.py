"""Desktop sampler rows run the published storage test and a varying-coordinate draw."""

from dataclasses import replace

import pytest

from tools.coverage import execution
from tools.coverage import gles_fragment_textures as textures
from tools.coverage import linking
from tools.coverage import opengl_sampler_pairs as samplers
from tools.coverage import probes, runner, validators

from .test_gl_counter_pairs import ES, GL
from .test_linking import _context
from .test_opengl_sampler_pairs import _changed, _feature

_PASS = {"matched": True, "gradient": True}


def _row(direction, name="textureProjOffset"):
    run = runner.run_input if direction == "input" else runner.run_output
    return run(_feature("glsl", name), "glsl")


def _offline(monkeypatch, reject=""):
    validated = []
    monkeypatch.setattr(runner, "lower", lambda feature: ("", ""))
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def validate(language, text, *args):
        assert language == "glsl"
        validated.append(text)
        return validators.Verdict(not reject or reject not in text, "shader rejected")

    monkeypatch.setattr(runner, "_validated", validate)
    return validated


@pytest.mark.parametrize("direction", ["input", "output"])
def test_every_original_and_gradient_uses_the_production_validation_path(
    monkeypatch, direction
):
    checked = _offline(monkeypatch)
    row = _row(direction)
    assert execution.executable(row), row
    assert row.sources[0] == probes.build(row.feature, "glsl").source
    assert all(t in checked and "outp[i] = r;" in t for t in row.sources)
    assert all(t in checked and "vec3(uv, 2.0)" in t for t in row.sampler_colors)
    for field in ("sources", "sampler_colors"):
        for index, text in enumerate(getattr(row, field)):
            assert samplers._shape(
                linking.prepared("glsl", "fragment", text),
                gradient=field == "sampler_colors",
                output=direction == "output" and index == 1,
            )
    for invalid in (
        {"reference": "gles"},
        {"partner_target": "vulkan"},
        {"sampler_colors": ()},
        {"direction": "pair"},
        {"sources": row.sources[:1]},
        {"feature": replace(row.feature, extension="GL_unknown")},
        {"feature": replace(row.feature, group="other")},
        {"feature": replace(row.feature, stage="vertex")},
    ):
        assert not execution.executable(replace(row, **invalid))


@pytest.mark.parametrize("reject", ["vec3(uv, 2.0)", "CROSSGL_LOCATION(0) in vec2 uv;"])
def test_an_invalid_gradient_does_not_replace_or_credit_the_original(
    monkeypatch, reject
):
    _offline(monkeypatch, reject)
    row = _row("output")
    assert row.outcome == "supported" and linking.linkable(row)
    assert not execution.executable(row) and not row.sampler_colors
    assert "gradient failed validation" in row.unrun


def test_the_host_rejects_unbounded_addresses_and_changed_bindings(monkeypatch):
    _offline(monkeypatch)
    row = _row("output")
    for gradient, before, after in (
        (False, "outp[i]", "outp[4000]"),
        (False, "uint i = 0u;", "uint i = 4000u;"),
        (False, "binding = 1", "binding = 0"),
        (False, "binding = opengl", "binding = vulkan"),
        (False, "CROSSGL_BINDING(0, 2, 0)", "CROSSGL_BINDING(0, 2, 1)"),
        (True, "binding = 0", "binding = 8"),
        (True, "CROSSGL_LOCATION(0)", "CROSSGL_LOCATION(1)"),
        (True, "void main()", "#define uv vec2(0)\nvoid main()"),
    ):
        text = (row.sampler_colors if gradient else row.sources)[1]
        assert before in text
        assert not samplers._shape(
            text.replace(before, after), gradient=gradient, output=True
        )


def test_linking_or_incomplete_sampling_cannot_stand_in_for_a_desktop_readback(
    monkeypatch,
):
    _offline(monkeypatch)
    row = _row("output")
    replies = []
    context = GL

    def worker(api, jobs, root):
        assert api == "opengl"
        (job,) = jobs
        assert job["sources"][0].startswith("#version 450 core\n")
        assert job["gradients"][0].startswith("#version 450 core\n")
        assert job["sources"][1] == row.sources[1]
        assert job["gradients"][1] == row.sampler_colors[1]
        linked = {"status": "linked"}
        return {
            0: {"native": linked, "translated": linked, "readback": replies}
        }, context

    monkeypatch.setattr(linking, "_link_chunk", worker)
    (skipped,), used = execution.run([row], ES)
    assert not used and skipped.unrun == samplers.NOT_SELECTED
    assert not execution.idle([skipped], runtimes=ES)
    for replies in (
        [],
        [_PASS],
        [_PASS, {"matched": True}],
        [_PASS, {"matched": True, "gradient": 1}],
        [_PASS, {"wrong": "missing driver"}],
        [_PASS, {"wrong": execution.DIVERGED}],
        [{"wrong": "bad probe"}, _PASS],
        [_PASS, {**_PASS, "wrong": "conflicting"}],
        [_PASS, _PASS, _PASS],
    ):
        (checked,), used = execution.run([row], GL)
        assert not used and not checked.runtime and checked.linked == GL
        assert execution.idle([checked]) == ["glsl (OpenGL fragment samplers)"]
    replies = [_PASS, _PASS]
    context = ES
    (checked,), used = execution.run([row], GL)
    assert not checked.runtime and not used
    context = GL
    (checked,), used = execution.run([row], GL)
    assert checked.linked == checked.runtime == GL and used == [GL]


def test_the_desktop_draw_observes_storage_pixels_projection_and_mips():
    if not validators.available("glsl") or not _context("opengl"):
        pytest.skip("requires glslang and a desktop OpenGL context")
    cases = []
    outcomes = []
    for name in textures.SIGNATURES:
        for direction in ("input", "output"):
            row = _row(direction, name)
            assert execution.executable(row), row
            cases.append(row)
            outcomes.append("match")
            edits = [
                ("sources", "outp[i] = r;", "outp[i] = r.yxzw;"),
                ("sources", "outp[i]", "outp[i + 1u]"),
                ("sampler_colors", "color = sampled;", "color = sampled.xxyz;"),
            ]
            if "Proj" in name:
                edits.append(("sampler_colors", "vec3(uv, 2.0)", "vec3(uv, 1.0)"))
            if name.endswith("Offset"):
                edits.append(("sampler_colors", "ivec2(1, ", "ivec2(0, "))
            for field, before, after in edits:
                for side in range(2):
                    cases.append(_changed(row, field, side, before, after))
                    outcomes.append("bad reference" if side == 0 else "wrong")
    checked, used = execution.run(cases, GL, workers=1)
    assert used == [GL]
    assert not execution.idle(checked)
    linked, contexts, unavailable = linking.run(checked)
    assert linked == checked and contexts == [GL] and not unavailable
    for actual, expected in zip(checked, outcomes, strict=True):
        assert actual.linked == GL
        if expected == "bad reference":
            assert actual.outcome == "supported" and not actual.runtime
            assert actual.unrun.startswith(f"on {GL}, its native probe "), actual
        else:
            assert actual.runtime == GL, actual
            if expected == "wrong":
                assert actual.outcome == "wrong"
                assert (
                    execution.DIVERGED in actual.detail
                    or execution._BROKEN["memory-corruption"] in actual.detail
                )
            else:
                assert actual.outcome == "supported" and not actual.unrun
