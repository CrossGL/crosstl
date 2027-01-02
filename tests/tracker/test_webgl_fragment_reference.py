"""Classify original WebGL fragment pixels separately from failed GL translations."""

from dataclasses import replace

import pytest

from tools.coverage import report, webgl, webgl_pairs
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage, probes

# First changed component in each of the eight actual Chromium draws. The second
# attachment, opposite winding and discarded pixels all have independent slots.
_PIXELS = {
    "fragment": (4, 0.125),
    "fragment-coordinate": (1, 1.875),
    "flat-interpolation": (0, 2),
    "point-coordinate": (0, 0.875),
    "discard": (0, 0.125),
    "front-facing": (66, 0),
    "fragment-depth": (0, -1),
    "multiple-render-targets": (68, 0.375),
}


def _draw(target, name, *, native=True, translated=False, change=None):
    feature = Feature(
        "webgl", webgl_pairs.FRAGMENTS[name], name, None, stage="fragment"
    )
    clean = list(webgl._pixels(name))
    damaged = clean.copy()
    slot, value = change or _PIXELS[name]
    assert value != clean[slot]
    damaged[slot] = value
    return webgl._judge(
        Result(feature, "pair", "supported", into=target),
        "Chromium and Mesa",
        [
            {"values": damaged if native else clean},
            {"values": damaged if translated else clean},
        ],
        device=webgl_pairs.device(target),
    )


def _report(rows):
    return {"pairs": report._pairs(rows, [], True), "backends": []}


def _check(*rows):
    return probes.matrix(_report(list(rows)), "o/r")


@pytest.mark.parametrize("target", ("gles", "glsl"))
def test_native_pixels_keep_one_issue_for_each_real_comparison(target):
    runtime = webgl_pairs.device(target)
    damaged = [_draw(target, name) for name in _PIXELS]
    assert all(row.unrun and not row.runtime for row in damaged)
    scan = _check(*damaged)
    (issue,) = scan.findings
    assert issue.key == f"pair-check/webgl/runtime/{runtime}"
    assert "fragment pixels" in issue.body and "unmeasured" in issue.body
    assert "scalar probe" not in issue.body
    assert items_of(issue.body) == {
        f"runtime/{runtime}/webgl/{target}/{row.feature.category}/{row.feature.name}"
        for row in damaged
    }
    # A shared error doesn't establish a translation result.
    assert (
        _check(*(_draw(target, n, translated=True) for n in _PIXELS)).findings
        == scan.findings
    )
    (old,) = issue.previous
    assert old.key == f"pair-check/{target}/runtime/{runtime}"
    opened = Issue(8, old.key, "open", old.title, old.body, old.labels, unclaimed=True)
    (update,) = engine.plan([scan], [opened])[0]
    assert (update.kind, update.number, update.key) == ("edit", 8, issue.key)
    active = engine.applied([opened], [(update, 8, 8)])
    clean = [_draw(target, name, native=False) for name in _PIXELS]
    for incomplete in (
        scan,
        _check(*clean[1:]),
        _check(*(replace(r, runtime="") for r in clean)),
    ):
        assert not engine.plan([incomplete], active)[0]
    (close,) = engine.plan([_check(*clean)], active)[0]
    assert (close.kind, close.number) == ("close", 8)


def test_only_the_original_and_exact_pixel_can_identify_the_browser():
    device = webgl_pairs.device("glsl")
    key = f"pair-check/webgl/runtime/{device}"
    row = _draw("glsl", "fragment-depth", change=(255, 0))
    assert row.unrun.endswith("Component 255 is 0, expected 1.")
    assert _check(row).findings[0].key == key
    for before, after in (
        ("Component 255", "Component 256"),
        ("Component 255", "Component 0255"),
        ("is 0", "is 1"),
        ("is 0", "is nan"),
        ("expected 1", "expected 2"),
        ("its native probe", "the translation"),
    ):
        edited = replace(row, unrun=row.unrun.replace(before, after))
        assert all(f.key != key for f in _check(edited).findings)
    target = _draw("glsl", "front-facing", native=False, translated=True)
    assert target.outcome == "wrong" and target.runtime == device
    assert [f.key for f in _check(row, target).findings] == [key]
    (separate,) = (
        f
        for f in coverage.matrix(_report([row, target]), "o/r").findings
        if not f.structural
    )
    assert items_of(separate.body) == {f"runtime/{device}/webgl/glsl/front-facing"}


def test_verified_pixel_does_not_reassign_a_different_blocked_target():
    device = webgl_pairs.device("gles")
    pixel = _draw("gles", "discard")
    incomplete = replace(
        _draw("gles", "fragment"),
        unrun=f"on {device}, its native probe did not run: incomplete readback",
    )
    assert not _check(incomplete).findings
    rejected = replace(
        incomplete,
        unrun=f"on {device}, the translation did not run (invalid)\nERROR: 0:7: bad expression",
    )
    result = _check(pixel, rejected)
    findings = {f.key: f for f in result.findings}
    assert set(findings) == {
        f"pair-check/{language}/runtime/{device}" for language in ("webgl", "gles")
    }
    reference = findings[f"pair-check/webgl/runtime/{device}"]
    assert not reference.previous
    assert items_of(reference.body) == {
        f"runtime/{device}/webgl/gles/control-flow/discard"
    }
    assert items_of(findings[f"pair-check/gles/runtime/{device}"].body) == {
        f"runtime/{device}/webgl/gles/stage/fragment"
    }
    for altered in (
        replace(pixel, feature=replace(pixel.feature, category="graphics")),
        replace(pixel, runtime=device),
        replace(pixel, validation_timeout="glslangValidator"),
    ):
        assert not any(f.key == reference.key for f in _check(altered).findings)
    # A direct check can already own the exact reference mismatch.
    direct = replace(
        pixel,
        direction="input",
        into="",
        unrun=pixel.unrun.replace(device, webgl.RUNTIME),
    )
    diagnosed = set()
    assert probes.rows(
        report.build([direct], ["webgl"], ["input"], execute=True),
        "o/r",
        diagnosed=diagnosed,
    ).findings
    assert not probes.matrix(_report([pixel]), "o/r", diagnosed=diagnosed).findings
