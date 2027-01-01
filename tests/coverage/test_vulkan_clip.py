"""Discard only fragments where either component of clip(float2) is negative."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_draws as draws
from tools.coverage import vulkan_projections as projections
from tools.coverage.model import PAIR, VOID, Feature, Param, Result, Signature, Type


def _clip(language):
    return Feature(
        language,
        "function",
        "clip",
        Signature(VOID, (Param(Type("float", (2,))),)),
        group="intrinsics" if language == "hlsl" else "hlsl",
        crossgl="clip",
        stage="fragment",
    )


@pytest.mark.parametrize("language,partner", [("slang", "hlsl"), ("hlsl", "slang")])
def test_only_the_two_matching_fragment_overloads_get_draws(language, partner):
    feature, other = _clip(language), _clip(partner)
    direct = Result(feature, "input", "supported")
    pair = replace(direct, direction=PAIR, into=partner)
    assert draws.accepts(direct) and draws.accepts(pair)
    assert projections.partners(feature, other)
    for invalid in (
        replace(feature, stage="compute"),
        replace(feature, language="glsl"),
        replace(feature, name="discard"),
        replace(feature, group="other"),
        replace(feature, category="control-flow"),
        replace(feature, signature=Signature(VOID, (Param(Type("float")),))),
        replace(feature, crossgl="discard"),
        replace(feature, target="hlsl"),
        replace(feature, extension="extra"),
        replace(feature, counterpart=feature.signature),
    ):
        assert not projections.partners(invalid, other)
        assert not draws.accepts(replace(direct, feature=invalid))
    for invalid in (
        replace(pair, into=language),
        replace(pair, into="wgsl"),
        replace(pair, reference=partner),
        replace(pair, partner_target="hlsl"),
        replace(pair, direction="output"),
    ):
        assert not draws.accepts(invalid)


def test_clip_keeps_zero_and_checks_color_and_depth_at_every_pixel():
    words = draws.expected("clip", "slang").view("<f4")
    assert words.shape == (80,)
    assert draws.expected("clip", "hlsl").tolist() == words.view("<u4").tolist()
    color = words[:64].reshape(4, 4, 4)
    depth = words[64:].reshape(4, 4)
    for y in range(4):
        for x in range(4):
            if x == 0 or y < 2:
                assert tuple(color[y, x]) == (-11, -12, -13, -14)
                assert depth[y, x] == 1
            else:
                assert tuple(color[y, x]) == ((x + 0.5) / 4, (y + 0.5) / 4, 0, 1)
                assert depth[y, x] == 0.375


def test_a_failed_clip_draw_cannot_replace_the_original_compiler_result(monkeypatch):
    row = Result(_clip("slang"), "input", "supported", validator="slangc")
    monkeypatch.setattr(
        runner, "_validated", lambda *a: validators.Verdict(False, "rejected")
    )
    result = runner._varying_draw(row)
    assert result.outcome == "supported" and result.validator == "slangc"
    assert not result.runtime and not result.sources
    assert "invalid native clip draw" in result.unrun


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_clip_checks_both_components_and_depth_on_lavapipe(tmp_path):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not all(lowering.can_lower(lang) for lang in ("slang", "hlsl", "glsl")):
        pytest.skip("needs slangc, DXC and glslang")
    if not validators.available("spirv"):
        pytest.skip("needs SPIR-V tools")
    jobs = []
    for language, target in (("slang", "hlsl"), ("hlsl", "slang")):
        feature = _clip(language)
        jobs.extend((feature, side, language) for side in ("input", "output"))
        jobs.append((feature, PAIR, target, _clip(target)))
    rows = runner.run(jobs, workers=1, keep=tmp_path)
    assert len(rows) == 6
    for row in rows:
        assert row.outcome == "supported" and draws.accepts(row)
        language = row.feature.language
        leg = "to-" + row.into if row.direction == PAIR else row.direction
        folder = tmp_path / (language + "-" + leg) / "clip"
        original = probes.build(row.feature, "crossgl" if leg == "output" else language)
        assert "outp" in original.source
        assert (folder / ("probe" + original.suffix)).read_text() == original.source
        native, translated = row.sources
        assert "StructuredBuffer" not in native + translated
        assert (folder / ("draw-native." + language)).read_text() == native
        assert (
            folder / ("draw-translated." + (row.into or language))
        ).read_text() == translated

    def changed(row, old, new):
        native, translated = row.sources
        assert old in translated
        return replace(row, sources=(native, translated.replace(old, new)))

    # Losing a component admits two or six pixels. Rejecting zero loses three.
    # Each pixel changes all four color components and one depth word.
    bad = [
        changed(rows[1], "0.375", "0.0"),
        changed(rows[2], "0.625", "0.0"),
        changed(rows[5], "0.625", "0.75"),
    ]
    # Returning the exact clear color hides a missed discard until depth is read.
    clear = "if (any(a < float2(0.0, 0.0))) return float4(-11, -12, -13, -14);"
    impostor = changed(rows[0], "clip(a);", clear)
    native, translated = impostor.sources
    both = replace(impostor, sources=(native.replace("clip(a);", clear), translated))
    checked, used = execution.run(
        [*rows, *bad, impostor, both], "vulkan-lavapipe", workers=1
    )
    assert used == ["vulkan-lavapipe"]
    assert len(checked) == 11
    for result in checked[:6]:
        assert result.outcome == "supported" and result.runtime == used[0]
    for result, count in zip(checked[6:10], (10, 30, 15, 10)):
        assert result.outcome == "wrong" and result.runtime == used[0]
        assert execution.failure(result.detail) == execution.DIVERGED
        assert f"{count} output words differ" in result.detail
    assert not checked[-1].runtime and "depth pixel (0, 0)" in checked[-1].unrun
