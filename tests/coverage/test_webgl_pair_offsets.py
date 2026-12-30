"""A zero offset and a nonzero one share coordinates but require independent draws."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    linking,
    pairs,
    report,
    runner,
    validators,
    webgl,
    webgl_pairs,
    webgl_textures,
)
from tools.coverage.model import Feature


def _pair(monkeypatch):
    name = "texelFetchOffset"
    f = Feature(
        "webgl",
        "function",
        name,
        webgl_textures._FUNCTIONS[name],
        crossgl=name,
        stage="fragment",
    )
    target = replace(f, language="glsl", stage="compute")
    monkeypatch.setattr(validators, "available", lambda *args: True)
    validated, saved = [], {}

    def accept(language, source, stage, *args):
        validated.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", accept)
    monkeypatch.setattr(
        runner, "_keep", lambda f, d, l, n, text: saved.update({n: text})
    )
    row = pairs.run_pair(f, "webgl", "glsl", target)
    assert execution.executable(row), row
    for lang, prefix, raw in (
        ("webgl", "", "probe.frag"),
        ("glsl", "translated-", "translated.frag"),
    ):
        for key in (raw, prefix + "projected.frag", prefix + "projected-offset.frag"):
            assert (lang, saved[key], "fragment") in validated
    return row


def test_the_zero_offset_cannot_stand_in_for_the_companion(monkeypatch):
    row = _pair(monkeypatch)
    native, other = row.companion_sources
    for sources in (
        (),
        (native,),
        (native, ""),
        row.sources,
        (native.replace("1, -1", "0, -1"), other),
        (native.replace("outp[i]", "outp[1]"), other),
    ):
        assert not execution.executable(replace(row, companion_sources=sources))
    for name in webgl_textures.NAMES:
        if not name.endswith("Offset"):
            continue
        samples, zero = webgl_textures.cases(name, shifted=False)
        shifted_inputs, shifted = webgl_textures.cases(name)
        assert samples == shifted_inputs
        assert len(zero) == len(shifted) == 64
        assert all(a != b for a, b in zip(zero, shifted))


def test_companion_sources_are_transient_and_keep_older_reports_mergeable(monkeypatch):
    row = _pair(monkeypatch)
    legacy = replace(row, companion_sources=(), sources=())
    assert row == legacy
    assert repr(row) == repr(legacy)

    def stored(result):
        return report.dumps(
            report.build([result], ["glsl"], [], cells=[("webgl", "glsl")])
        )

    current = stored(row)
    assert "companion_sources" not in current and "#version" not in current
    older, new = report.loads(stored(legacy)), report.loads(current)
    assert older["pairs"] == new["pairs"]
    assert report.merge([older])["pairs"] == report.merge([new])["pairs"]


@pytest.mark.parametrize(
    "failure", ("missing", "truncated", "bad-native", "missing-browser")
)
def test_a_missing_or_invalid_second_draw_is_unmeasured(monkeypatch, failure):
    row = _pair(monkeypatch)
    name = row.feature.name
    unshifted = webgl_textures.cases(name, shifted=False)[1]
    shifted = webgl_textures.cases(name)[1]
    calls = []

    def read(items):
        source = items[0][1].sources[0]
        calls.append(source)
        if source == row.sources[0]:
            return "Chromium", [[{"values": unshifted}]]
        if failure == "missing-browser":
            raise RuntimeError("browser unavailable")
        return "Chromium", [
            [{"values": unshifted if failure == "bad-native" else shifted}]
        ]

    def translated(api, jobs, root):
        extra = jobs[0]["webgl_pair"] == row.companion_sources[1]
        if extra and failure == "missing":
            return {}, webgl_pairs.DEVICES["glsl"]
        values = shifted if extra and failure != "bad-native" else unshifted
        if extra and failure == "truncated":
            values = values[:-1]
        return {0: {"values": values, "version": "GL"}}, webgl_pairs.DEVICES["glsl"]

    monkeypatch.setattr(webgl, "_readbacks", read)
    monkeypatch.setattr(linking, "_link_chunk", translated)
    (missing,), used = execution.run([row], webgl_pairs.device("glsl"))
    assert calls == [row.sources[0], row.companion_sources[0]]
    assert not used and not missing.runtime and missing.unrun
    assert missing.outcome == "supported" and execution.idle([missing]) == [
        "webgl to glsl"
    ]
    assert (
        missing.sources == row.sources
        and missing.companion_sources == row.companion_sources
    )
