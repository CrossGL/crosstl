"""Raw storage, independent UV gradients and actual ES/desktop contexts in the same pair."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
)
from tools.coverage import gles_fragment_textures as textures
from tools.coverage import (
    linking,
    opengl_pairs,
    opengl_sampler_pairs,
    pairs,
    probes,
    runner,
    validators,
)
from tools.coverage.model import Feature

from .test_gl_counter_pairs import BOTH, ES, GL
from .test_gl_counter_pairs import _pair as counter
from .test_linking import _context


def _feature(language, name):
    return Feature(
        language,
        "function",
        name,
        textures.SIGNATURES[name],
        group="texture-functions",
        crossgl=name,
        stage="fragment",
    )


def _pair(language="glsl", name="textureProjOffset"):
    target = "gles" if language == "glsl" else "glsl"
    return pairs.run_pair(
        _feature(language, name), language, target, _feature(target, name)
    )


def _changed(row, field, side, before, after):
    texts = list(getattr(row, field))
    assert before in texts[side]
    texts[side] = texts[side].replace(before, after, 1)
    return replace(row, **{field: tuple(texts)})


@pytest.mark.parametrize("language", ["gles", "glsl"])
def test_the_gradient_keeps_both_storage_shaders_and_requires_a_real_partner(
    monkeypatch, language
):
    monkeypatch.setattr(validators, "available", lambda *args: True)
    seen = []

    def accept(lang, text, *args):
        seen.append((lang, text))
        return validators.Verdict(True, "")

    monkeypatch.setattr(runner, "_validated", accept)
    row = _pair(language)
    assert row.outcome == "supported" and execution.executable(row)
    assert row.sources[0] == probes.build(row.feature, language).source
    for side, lang in enumerate((row.feature.language, row.into)):
        assert "outp[i] = r;" in row.sources[side] and (lang, row.sources[side]) in seen
        assert (
            "outp[" not in row.sampler_colors[side]
            and (lang, row.sampler_colors[side]) in seen
        )
        assert "vec3(uv, 2.0)" in row.sampler_colors[side]
    for change in (
        dict(sampler_colors=()),
        dict(sampler_colors=row.sampler_colors[::-1]),
        dict(reference="glsl"),
        dict(partner_target="vulkan"),
        dict(storage_offset=8),
        dict(storage_format="rgba32f"),
    ):
        assert not execution.executable(replace(row, **change))
    for change in (
        dict(signature=None),
        dict(stage="compute"),
        dict(target="vulkan"),
        dict(group="other"),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **change))
        )
    assert not opengl_pairs.applies(replace(row, into="spirv"))
    assert not opengl_pairs.applies(replace(row, direction="input", into=""))


@pytest.mark.parametrize(
    "language,gradient", [("glsl", False), ("glsl", True), ("gles", True)]
)
def test_an_invalid_native_or_companion_program_cannot_count(
    monkeypatch, language, gradient
):
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def check(lang, text, *args):
        failed = language == lang and gradient == ("sampled =" in text)
        return validators.Verdict(not failed, "invalid fixture" if failed else "")

    monkeypatch.setattr(runner, "_validated", check)
    row = _pair()
    assert row.outcome == "supported" and row.sources and not row.sampler_colors
    assert not execution.executable(row) and "invalid fixture" in row.unrun


def test_missing_or_conflicting_evidence_does_not_run(monkeypatch):
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(True, "")
    )
    row = _pair()
    missing = ES

    def worker(api, jobs, root):
        device = GL if api == "opengl" else ES
        return {
            0: dict(
                context=device, device=device, matched=True, gradient=device != missing
            )
        }, device

    monkeypatch.setattr(linking, "_link_chunk", worker)
    for missing in (ES, GL):
        (checked,), used = execution.run([row], BOTH)
        assert not used and not checked.runtime and "missing readback" in checked.unrun
        assert execution.idle([checked])


def test_unknown_buffer_access_is_never_dispatched():
    name = "texture"
    native = probes.build(_feature("gles", name), "gles").source
    assert opengl_sampler_pairs._shape(native, gradient=False)
    for before, after in (
        ("outp[i]", "outp[4000]"),
        ("uint i = 0u;", "uint i = 500u;"),
        ("binding = 1", "binding = 2"),
        ("binding = 8", "binding = 4"),
    ):
        assert before in native
        assert not opengl_sampler_pairs._shape(
            native.replace(before, after), gradient=False
        )


def test_both_programs_observe_store_coordinates_mip_projection_and_guard_words():
    pytest.importorskip("moderngl")  # the counter in this mixed batch uses ModernGL
    if not validators.available("glsl") or not all(
        _context(api) for api in ("opengl", "opengles")
    ):
        pytest.skip("requires glslang and both GL contexts")
    cases = [counter()]
    outcomes = []
    corrupt = execution._BROKEN["memory-corruption"]
    for language in ("gles", "glsl"):
        for name in textures.SIGNATURES:
            row = _pair(language, name)
            assert execution.executable(row), row
            cases.append(row)
            outcomes.append("match")
            mutations = [
                ("sources", "outp[i] = r;", "outp[i] = r.yxzw;", execution.DIVERGED),
                ("sources", "outp[i]", "outp[i + 1u]", corrupt),
                (
                    "sources",
                    "color = vec4(0.0);",
                    "color = vec4(0.5);",
                    execution.DIVERGED,
                ),
                (
                    "sampler_colors",
                    "color = sampled;",
                    "color = sampled.xxyw;",
                    execution.DIVERGED,
                ),
                (
                    "sampler_colors",
                    "u0, vec3(uv," if "Proj" in name else "u0, uv",
                    "u0, vec3(uv.yx," if "Proj" in name else "u0, uv.yx",
                    execution.DIVERGED,
                ),
            ]
            if name == "texture":
                # A write through the read-only input's declared storage block
                # must not survive even if the sampled output was correct.
                for side, prefix in enumerate(("", "b0.")):
                    cases.append(
                        _changed(
                            row,
                            "sources",
                            side,
                            "outp[i] = r;",
                            f"outp[i] = r; {prefix}fin[i] = 42.0;",
                        )
                    )
                    outcomes.append("bad reference" if side == 0 else corrupt)
                mutations.append(
                    (
                        "sampler_colors",
                        "texture(u0, uv)",
                        "textureLod(u0, uv, 0.0)",
                        execution.DIVERGED,
                    )
                )
            if name.endswith("Offset"):
                mutations.extend(
                    [
                        ("sampler_colors", "ivec2(1,", "ivec2(0,", execution.DIVERGED),
                        ("sampler_colors", "-1", "0", execution.DIVERGED),
                    ]
                )
            if "Proj" in name:
                mutations.append(
                    (
                        "sampler_colors",
                        "vec3(uv, 2.0)",
                        "vec3(uv, 1.0)",
                        execution.DIVERGED,
                    )
                )
            for field, old, new, reason in mutations:
                cases.extend(_changed(row, field, side, old, new) for side in (0, 1))
                outcomes.extend(("bad reference", reason))
    (compute, *results), used = execution.run(cases, BOTH)
    assert set(used) == {GL, ES} and compute.runtime and compute.outcome == "supported"
    for row, expected in zip(results, outcomes, strict=True):
        if expected == "bad reference":
            assert row.unrun and not row.runtime and row.outcome == "supported", row
            assert "native probe" in row.unrun
        else:
            runtime = f"{ES}-to-{GL}" if row.into == "glsl" else f"{GL}-to-{ES}"
            assert row.runtime == runtime, row
            if expected == "match":
                assert row.outcome == "supported" and "unit 8" in row.detail
                assert "4x4 gradient draw" in row.detail
            else:
                assert (
                    row.outcome == "wrong" and execution.failure(row.detail) == expected
                ), row


def test_an_invalid_original_translation_stays_wrong(monkeypatch):
    monkeypatch.setattr(validators, "available", lambda *args: True)

    def reject(lang, text, *args):
        if lang == "gles" and "fragColor" in text:
            return validators.Verdict(False, "invalid original translation")
        return validators.Verdict(True, "")

    monkeypatch.setattr(runner, "_validated", reject)
    row = _pair()
    assert row.outcome == "wrong" and row.detail == "invalid original translation"
    assert not row.sampler_colors and not execution.executable(row)


@pytest.mark.parametrize("pixel", [(0, 0, 0, 0, 2), (1, 0, 5, 5, 3)])
def test_every_border_component_is_checked(monkeypatch, pixel):
    from tools.coverage import gles_fragments

    class Driver:
        def _gl(self, *args):
            return lambda: 0

    monkeypatch.setattr(opengl_sampler_pairs, "_original", lambda *args: "")
    f = _feature("glsl", "texture")
    expected = gles_fragments._expected(f.name)
    expected[pixel] += 1.0
    monkeypatch.setattr(gles_fragments, "_read", lambda *args: expected)
    native = probes.build(f, "glsl").source
    gradient = textures.source(f.name, probes.DIALECTS["glsl"])
    failed = opengl_sampler_pairs.compare(Driver(), native, gradient, f.name)
    assert failed["wrong"].startswith(execution.DIVERGED)
    assert f"pixel ({pixel[3]}, {pixel[2]}), channel {pixel[4]}" in failed["wrong"]
