"""Only the two validated native layouts can be compared to the browser."""

from dataclasses import replace

import pytest

from tools.coverage import execution, webgl
from tools.coverage import webgl_from_vulkan as host
from tools.coverage import webgl_pairs
from tools.coverage.model import Feature, Result

_ORIGINAL = {
    "glsl": "#version 460\nvoid main() {}",
    "hlsl": "float4 main(float2 uv : TEXCOORD0) : SV_Target {}",
    "slang": '[shader("fragment")]\nfloat4 main(float2 uv : TEXCOORD0) : SV_Target {}',
    "wgsl": "@fragment\nfn main() {}",
}


def _row(source="glsl", name="fragment"):
    feature = Feature(source, webgl_pairs.FRAGMENTS[name], name, None, stage="fragment")
    return Result(
        feature,
        "pair",
        "supported",
        validator="glslangValidator",
        into="webgl",
        sources=(_ORIGINAL[source], "#version 300 es\ntranslation"),
    )


def test_webgl_needs_the_exact_source_language_role_and_native_profile():
    for source in _ORIGINAL:
        for name in host.NAMES:
            row = _row(source, name)
            partner = replace(row.feature, language="webgl")
            assert host.matches(row.feature, partner)
            assert execution.executable(row)
            for options in (
                dict(stage="vertex"),
                dict(target="vulkan"),
                dict(spelling="different"),
                dict(extension="GL_EXT_example"),
                dict(name="fragment-depth"),
                dict(category="function"),
            ):
                changed = replace(row.feature, **options)
                assert not host.matches(changed, partner)
                assert not host.matches(row.feature, replace(partner, **options))
                assert not execution.executable(replace(row, feature=changed))
            for other, shader in _ORIGINAL.items():
                if other != source:
                    assert not execution.executable(
                        replace(row, sources=(shader, row.sources[1]))
                    )

    row = _row()
    for broken in (
        replace(row, sources=()),
        replace(row, sources=row.sources[::-1]),
        replace(row, sources=(row.sources[0], "#version 320 es\ntranslation")),
        replace(row, partner_target="alt"),
        replace(row, reference="glsl"),
        replace(row, companion_sources=row.sources),
        replace(row, projected_colors=row.sources),
        replace(row, direction="input"),
        replace(row, validator="naga"),
        replace(row, validation_timeout="glslangValidator"),
        replace(row, rejected={"source": row.sources[0]}),
        replace(row, withheld="unknown"),
        replace(row, sampler_colors=row.sources),
    ):
        assert not host.accepts(broken)
        (result,), used = execution.run([replace(broken, runtime=host.RUNTIME)], "none")
        assert not result.runtime and not used


@pytest.mark.parametrize(
    "device", ["none", *host.DEVICES, "opengl-llvmpipe,webgl2-swiftshader"]
)
def test_one_device_cannot_retain_a_previous_comparison(device):
    row = replace(_row(), runtime=host.RUNTIME)
    (result,), used = execution.run([row], device)
    assert not result.runtime and not used and result.unrun == host.NOT_SELECTED


def _preserved(device="llvmpipe", runtime=host.DEVICES[0]):
    return {
        "outcome": "preserved",
        "execution": {"status": "executed", "device": device, "runtime": runtime},
    }


@pytest.mark.parametrize("device", ["available", host.RUNTIME, ",".join(host.DEVICES)])
def test_both_apis_must_read_their_own_exact_program(monkeypatch, device):
    row = _row("wgsl", "multiple-render-targets")

    def native(items, root):
        assert items == [(0, row)]
        return {0: _preserved()}, ""

    def browser(items):
        ((index, target),) = items
        assert (
            index == 0
            and target.sources == (row.sources[1],)
            and target.feature == row.feature
        )
        return (
            "Chromium 156. WebGL 2.0. SwiftShader.",
            [[{"words": host._expected(row.feature.name)}]],
            "",
        )

    monkeypatch.setattr(host, "_originals", native)
    monkeypatch.setattr(webgl, "read_batch", browser)
    (result,), used = execution.run([row], device)
    assert result.sources == row.sources and not result.unrun
    assert result.runtime == host.RUNTIME and set(used) == set(host.DEVICES)
    assert not execution.idle([result])


@pytest.mark.parametrize(
    "missing",
    [
        "source",
        "device",
        "api",
        "browser",
        "renderer",
        "batch",
        "reply",
        "length",
        "type",
        "invalid",
        "conflict",
        "malformed",
        "error",
    ],
)
def test_incomplete_or_ambiguous_evidence_does_not_measure_a_pair(monkeypatch, missing):
    row = replace(_row(), runtime=host.RUNTIME)
    original = _preserved()
    if missing == "device":
        original = _preserved("other")
    if missing == "api":
        original = _preserved(runtime=host.DEVICES[1])
    records = {} if missing == "source" else {0: original}
    monkeypatch.setattr(host, "_originals", lambda *_: (records, ""))
    words = host._expected(row.feature.name)
    if missing == "length":
        words.pop()
    if missing == "type":
        words[2] = False
    if missing == "invalid":
        words[2] = -1
    reply = {"words": words}
    if missing == "conflict":
        reply["rejected"] = "other evidence"
    if missing == "malformed":
        reply = {"unrun": [1, 2]}
    replies = [] if missing == "batch" else [[] if missing == "reply" else [reply]]
    identity = "" if missing == "browser" else "Chromium 156. WebGL 2.0. SwiftShader."
    if missing == "renderer":
        identity = "Chromium 156. WebGL 2.0. Other."
    error = "batch failed" if missing == "error" else ""
    monkeypatch.setattr(webgl, "read_batch", lambda *_: (identity, replies, error))
    (result,), used = execution.run([row], host.RUNTIME)
    assert (
        result.outcome == "supported"
        and result.unrun
        and not result.runtime
        and not used
    )
    assert execution.idle([result]) == ["glsl to webgl"]


def test_the_browser_cannot_invert_a_zero_channel_or_drop_the_last_attachment():
    row = _row("slang", "multiple-render-targets")
    for offset, replacement in ((2, 0x80000000), (127, 0)):
        words = host._expected(row.feature.name)
        words[offset] = replacement
        result = host._judge(
            row, _preserved(), "Chromium 156. WebGL 2.0. SwiftShader.", {"words": words}
        )
        assert result.runtime == host.RUNTIME and result.outcome == "wrong"
        assert execution.failure(result.detail) == execution.DIVERGED
        assert f"Component {offset} " in result.detail


@pytest.mark.parametrize(
    "name", ("discard", "front-facing", "flat-interpolation", "fragment-coordinate")
)
def test_vulkan_geometry_and_normal_browser_draws_are_required_independently(name):
    row = _row("hlsl", name)
    assert execution.executable(row)
    renderer = "Chromium WebGL 2.0 SwiftShader"
    ordinary = host._expected(name)
    aligned = host._expected(name, quad=True)
    assert aligned == list(host.vulkan_draws.expected(name)[:64])
    assert ordinary != aligned
    both = {"words": ordinary, "quad": aligned}
    result = host._judge(row, _preserved(), renderer, both)
    assert result.runtime == host.RUNTIME and result.outcome == "supported"
    for key, words in both.items():
        invalid = [*words[:-1], True]
        for reply in ({key: words}, both | {key: words[:-1]}, both | {key: invalid}):
            result = host._judge(row, _preserved(), renderer, reply)
            assert not result.runtime and result.unrun
        changed = words.copy()
        changed[-1] ^= 1
        result = host._judge(row, _preserved(), renderer, both | {key: changed})
        assert result.runtime == host.RUNTIME and result.outcome == "wrong"
        assert execution.failure(result.detail) == execution.DIVERGED
        assert ("Vulkan geometry" in result.detail) == (key == "quad")
