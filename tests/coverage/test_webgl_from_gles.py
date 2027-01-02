"""Exact routes, shader roles and withheld results on the reverse WebGL path."""

from dataclasses import replace

import pytest

from tools.coverage import execution, linking, webgl
from tools.coverage import webgl_from_gles as host
from tools.coverage import webgl_pairs
from tools.coverage.model import Feature, Result


def _row():
    return Result(
        Feature("gles", "stage", "fragment", None, stage="fragment"),
        "pair",
        "supported",
        into="webgl",
        sources=("#version 320 es\noriginal", "#version 300 es\ntranslation"),
    )


def test_only_the_exact_fragment_profiles_are_eligible():
    row = _row()
    feature = row.feature
    partner = replace(feature, language="webgl")
    assert host.matches(feature, partner)
    assert execution.executable(row)
    for name, category in webgl_pairs.FRAGMENTS.items():
        left = replace(feature, name=name, category=category)
        right = replace(partner, name=name, category=category)
        assert host.matches(left, right)
        assert execution.executable(replace(row, feature=left))
    for option in (
        {"stage": "vertex"},
        {"category": "function"},
        {"target": "tint"},
        {"spelling": "same"},
        {"counterpart": "alt"},
        {"extension": "GL_FOO"},
        {"name": "unknown"},
    ):
        assert not host.matches(replace(feature, **option), partner)
        assert not host.matches(feature, replace(partner, **option))
        assert not execution.executable(
            replace(row, feature=replace(feature, **option))
        )
    for other in (
        replace(row, direction="output"),
        replace(row, into="glsl"),
        replace(row, feature=replace(feature, language="glsl")),
        replace(row, partner_target="alternate"),
        replace(row, reference="webgl"),
        replace(row, companion_sources=row.sources),
        replace(row, sources=row.sources[::-1]),
        replace(row, sources=(row.sources[0], row.sources[0])),
        replace(row, sources=()),
    ):
        assert not host.accepts(other)
        (replay,), used = execution.run([replace(other, runtime=host.RUNTIME)], "none")
        assert not used and not replay.runtime


@pytest.mark.parametrize(
    "selected", ["none", *host.DEVICES, webgl_pairs.device("gles")]
)
def test_a_replay_requires_both_devices_in_the_correct_order(selected):
    row = replace(_row(), runtime=host.RUNTIME)
    (result,), used = execution.run([row], selected)
    assert result.unrun == host.NOT_SELECTED
    assert not result.runtime and not used


@pytest.mark.parametrize(
    "selected", ["available", host.RUNTIME, ",".join(host.DEVICES)]
)
def test_each_device_receives_exactly_its_own_source(monkeypatch, selected):
    row = _row()
    values = list(webgl._pixels(row.feature.name))

    def native(api, jobs, root):
        assert api == "opengles"
        (job,) = jobs
        assert job["webgl_pair"] == row.sources[0] and job["native_es"] is True
        return {
            job["id"]: {"version": "OpenGL ES 3.2 Mesa", "values": values}
        }, host.DEVICES[0]

    def browser(items):
        ((_, translated),) = items
        assert translated.sources == (row.sources[1],)
        return "Chromium", [[{"values": values}]], ""

    monkeypatch.setattr(linking, "_link_chunk", native)
    monkeypatch.setattr(webgl, "read_batch", browser)
    (result,), used = execution.run([row], selected)
    assert result.sources == row.sources and not result.unrun
    assert result.runtime == host.RUNTIME and set(used) == set(host.DEVICES)


@pytest.mark.parametrize(
    "missing",
    ["es", "browser", "profile", "native", "translated", "batch", "pixel", "context"],
)
def test_incomplete_readbacks_never_retain_a_prior_match(monkeypatch, missing):
    row = replace(_row(), runtime=host.RUNTIME)
    values = list(webgl._pixels(row.feature.name))
    version = "OpenGL ES 3.1 Mesa" if missing == "profile" else "OpenGL ES 3.2 Mesa"
    device = "opengl-llvmpipe" if missing == "es" else host.DEVICES[0]
    records = {} if missing == "native" else {0: {"version": version, "values": values}}
    monkeypatch.setattr(linking, "_link_chunk", lambda *_: (records, device))
    replies = [[{"values": values}]]
    if missing == "batch":
        replies = []
    if missing == "translated":
        replies = [[]]
    if missing == "pixel":
        replies = [[{"values": values[:-1]}]]
    if missing == "context":
        replies = [[{"unrun": "no floating-point framebuffer"}]]
    browser = "" if missing == "browser" else "Chromium"
    monkeypatch.setattr(webgl, "read_batch", lambda _: (browser, replies, ""))
    (result,), used = execution.run([row], host.RUNTIME)
    assert (
        result.outcome == "supported"
        and result.unrun
        and not result.runtime
        and not used
    )


@pytest.mark.parametrize("name", sorted(host.NAMES))
def test_reverse_pairs_keep_exactly_the_two_compiler_checked_shaders(monkeypatch, name):
    from tools.coverage import pairs, runner, validators

    stage = "vertex" if name in webgl_pairs.VERTICES else "fragment"
    feature = Feature("gles", webgl_pairs.ORIGINALS[name], name, None, stage=stage)
    partner = replace(feature, language="webgl")
    checked, saved = [], {}
    monkeypatch.setattr(validators, "available", lambda *_: True)
    monkeypatch.setattr(runner, "_keep", lambda f, d, l, n, s: saved.update({n: s}))

    def validate(language, source, stage, *args):
        checked.append((language, source, stage))
        return validators.Verdict(True)

    monkeypatch.setattr(runner, "_validated", validate)
    row = pairs.run_pair(feature, "gles", "webgl", partner)
    assert execution.executable(row)
    suffix = stage[:4]
    assert row.sources == (saved[f"probe.{suffix}"], saved[f"translated.{suffix}"])
    assert ("gles", row.sources[0], stage) in checked
    assert ("webgl", row.sources[1], stage) in checked

    def reject_original(language, source, stage, *args):
        return validators.Verdict(language != "gles", "native failure")

    monkeypatch.setattr(runner, "_validated", reject_original)
    blocked = pairs.run_pair(feature, "gles", "webgl", partner)
    assert not execution.executable(blocked)
    assert "native failure" in blocked.unrun


def test_es_vertex_and_browser_target_evidence_cannot_substitute_for_one_another(
    monkeypatch,
):
    from tools.coverage import gles_qualifiers, webgl_invariant

    row = replace(
        _row(),
        feature=Feature("gles", "graphics", "invariant-position", None, stage="vertex"),
    )
    assert execution.executable(row)
    assert not execution.executable(
        replace(row, feature=replace(row.feature, stage="fragment"))
    )
    assert not execution.executable(replace(row, sources=row.sources[::-1]))
    values = list(webgl._positions(row.feature.name))
    typed = "highp 4-component vector of float"
    tree = (
        "Shader version: 320\n"
        "0:6  Function Definition: main( ( global void)\n"
        f"0:7      move second child to first child ( temp {typed})\n"
        f"0:7        gl_Position: direct index for structure ( invariant gl_Position {typed} Position)\n"
        "0:?   Linker Objects\n"
        f"0:?     'position' (layout( location=0) in {typed})\n"
    )

    def glslang(source, stage):
        assert source == row.sources[0] and stage == "vert"
        return output

    monkeypatch.setattr(gles_qualifiers, "intermediate_tree", glslang)
    monkeypatch.setattr(
        webgl_invariant, "position", lambda text: True if text == "ANGLE" else None
    )
    native = {"values": values, "module": "ANGLE"}

    def judge(module):
        translated = {"values": values, "module": module}
        return webgl._judge(
            row, "Mesa and Chromium", [native, translated], device=host.RUNTIME
        )

    output = tree
    assert judge("ANGLE").runtime == host.RUNTIME
    assert "translation has no verified" in judge(None).unrun
    for output in (
        "",
        tree.replace("main(", "helper("),
        tree.replace("highp ", ""),
        tree.replace("invariant ", ""),
    ):
        result = judge("ANGLE")
        assert not result.runtime and "native probe has no verified" in result.unrun
    native_source, target = row.sources
    for directive in ("#ifdef GL_VENDOR", "#pragma STDGL invariant(all)"):
        other = replace(row, sources=(native_source + "\n" + directive, target))
        assert webgl_invariant.native_position(other) is None


@pytest.mark.parametrize(
    "name, flag", [("view-index", "multiview"), ("centroid-interpolation", "centroid")]
)
def test_each_special_draw_requires_its_own_controls(monkeypatch, name, flag):
    from tools.coverage import gles_qualifiers

    row = replace(
        _row(),
        feature=Feature("gles", "graphics", name, None, stage="fragment"),
    )
    values = list(webgl._pixels(name))
    native = {"values": values, flag: True}
    translated = {**native, "control": values}
    trees = {}
    for source, version, field in zip(
        row.sources, (320, 300), ("'uv' (layout( location=0)", "'cgl_location_0' (")
    ):
        varying = field + " centroid smooth in highp 2-component vector of float)"
        trees[source] = (
            f"Shader version: {version}\n"
            "0:6  Function Definition: main( ( global void)\n"
            f"0:7          {varying}\n"
            f"0:?   Linker Objects\n0:?     {varying}\n"
        )

    monkeypatch.setattr(
        gles_qualifiers, "intermediate_tree", lambda source, stage: trees[source]
    )

    def judge(first=native, second=translated):
        return webgl._judge(
            row, "Mesa and Chromium", [first, second], device=host.RUNTIME
        )

    matched = judge()
    assert matched.runtime == host.RUNTIME and matched.outcome == "supported"
    (disabled,), used = execution.run([matched], "none")
    assert not used and not disabled.runtime
    for record in (native, translated):
        for bad in (None, 1, False):
            broken = {**record, flag: bad}
            result = judge(first=broken) if record is native else judge(second=broken)
            assert result.unrun and not result.runtime
    for bad in (None, values[:-4], [99.0, *values[1:]]):
        result = judge(second=dict(translated, control=bad))
        assert "inconclusive WebGL" in result.unrun and not result.runtime
    if name == "view-index":
        for role in ("first", "second"):
            result = judge(**{role: {"unrun": "no two-view OVR_multiview2 support"}})
            assert "OVR_multiview2" in result.unrun and not result.runtime
        return
    for source, role in zip(row.sources, ("native probe", "translation")):
        tree = trees[source]
        for old, new in (
            ("Shader version: 3", "Shader version: 4"),
            ("centroid smooth", "smooth"),
            ("main(", "unused("),
            ("highp ", ""),
            ("location=0" if source == row.sources[0] else "cgl_location_0", "other"),
        ):
            trees[source] = tree.replace(old, new, 1)
            result = judge()
            assert role in result.unrun and not result.runtime
        trees[source] = "".join(tree.rsplit("centroid ", 1))
        assert not judge().runtime
        trees[source] = tree
