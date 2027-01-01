"""A transform feedback mismatch in the browser belongs to the WebGL reference."""

from dataclasses import replace

import pytest

from tools.coverage import report, webgl, webgl_pairs
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage, probes

# First differing components observed after changing only the original scale,
# point size, vertex or instance index on Chromium's SwiftShader renderer.
_CHANGED = {
    "vertex": (0, -0.25),
    "point-size": (4, 1),
    "vertex-index": (0, 0.5),
    "instance-index": (0, 0.5),
}


def _draw(target, name="vertex", *, native=True, translated=False):
    feature = Feature("webgl", webgl_pairs.VERTICES[name], name, None, stage="vertex")
    clean = list(webgl._positions(name))
    damaged = clean.copy()
    slot, damaged_slot = _CHANGED[name]
    damaged[slot] = damaged_slot
    return webgl._judge(
        Result(feature, "pair", "supported", into=target),
        "Chromium and Mesa",
        [
            {"values": damaged if native else clean},
            {"values": damaged if translated else clean},
        ],
        device=webgl_pairs.device(target),
    )


def _scan(*rows, diagnosed=None):
    return probes.matrix(
        {"pairs": report._pairs(list(rows), [], True)}, "o/r", diagnosed=diagnosed
    )


@pytest.mark.parametrize("target", ("glsl", "gles"))
def test_failed_browser_positions_reuse_one_issue_and_need_each_affected_route(target):
    runtime = webgl_pairs.device(target)
    rows = [_draw(target, name) for name in _CHANGED]
    assert all(not row.runtime for row in rows)
    scan = _scan(*rows)
    assert _scan(*reversed(rows)).findings == scan.findings
    assert (
        _scan(*(_draw(target, n, translated=True) for n in _CHANGED)).findings
        == scan.findings
    )
    (finding,) = scan.findings
    assert finding.key == f"pair-check/webgl/runtime/{runtime}"
    assert items_of(finding.body) == {
        f"runtime/{runtime}/webgl/{target}/{r.feature.category}/{r.feature.name}"
        for r in rows
    }
    assert (
        "vertex" in finding.body
        and "Chromium" in finding.body
        and "unmeasured" in finding.body
    )
    assert all(f"--feature {n}" in finding.body for n in _CHANGED)
    (old,) = finding.previous
    assert old.key == f"pair-check/{target}/runtime/{runtime}"
    issue = Issue(7, old.key, "open", old.title, old.body, old.labels, unclaimed=True)
    (rename,) = engine.plan([scan], [issue])[0]
    assert (rename.kind, rename.key, rename.number) == (
        "edit",
        finding.key,
        issue.number,
    )
    active = engine.applied([issue], [(rename, issue.number, issue.id)])
    fixed = [_draw(target, n, native=False) for n in _CHANGED]
    for partial in (
        scan,
        _scan(*fixed[:-1]),
        _scan(*(replace(r, runtime="") for r in fixed)),
        _scan(*(replace(r, runtime=webgl.RUNTIME) for r in fixed)),
        _scan(*(replace(r, runtime=webgl_pairs.DEVICES[target]) for r in fixed)),
    ):
        assert not engine.plan([partial], active)[0]
    (close,) = engine.plan([_scan(*fixed)], active)[0]
    assert (close.kind, close.number) == ("close", issue.number)


def test_only_exact_native_evidence_belongs_to_the_browser():
    row = _draw("gles")
    device = webgl_pairs.device("gles")
    key = f"pair-check/webgl/runtime/{device}"
    assert row.unrun.endswith("Component 0 is -0.25, expected -0.5.")
    for before, after in (
        ("Component 0", "Component 28"),
        ("-0.25", "-0.5"),
        ("-0.5", "-0.75"),
        ("-0.25", "nan"),
        ("-0.25", "-0.250000001"),
        ("its native probe", "the translation"),
        (device, webgl_pairs.device("glsl")),
    ):
        assert all(
            f.key != key
            for f in _scan(
                replace(row, unrun=row.unrun.replace(before, after))
            ).findings
        )
    for other in (
        replace(row, feature=replace(row.feature, category="graphics")),
        replace(row, feature=replace(row.feature, name="unknown")),
        replace(row, runtime=device),
        replace(row, runtime_failures={device: "timeout"}),
        replace(row, validation_timeout="glslangValidator"),
    ):
        assert all(f.key != key for f in _scan(other).findings)
    direct = replace(
        row, direction="input", into="", unrun=row.unrun.replace(device, webgl.RUNTIME)
    )
    diagnosed = set()
    assert probes.rows(
        report.build([direct], ["webgl"], ["input"], execute=True),
        "o/r",
        diagnosed=diagnosed,
    ).findings
    assert not _scan(row, diagnosed=diagnosed).findings
    wrong = _draw("gles", "point-size", native=False, translated=True)
    scan = _scan(row, wrong)
    assert [f.key for f in scan.findings] == [key]
    cell = {"pairs": report._pairs([row, wrong], [], True), "backends": []}
    (actual,) = (f for f in coverage.matrix(cell, "o/r").findings if not f.structural)
    assert items_of(actual.body) == {f"runtime/{device}/webgl/gles/point-size"}


def test_vertex_feedback_and_other_checks_keep_their_independent_evidence():
    target = "glsl"
    device = webgl_pairs.device(target)
    vertex = _draw(target)
    scalar = replace(
        vertex,
        feature=Feature("webgl", "type", "vector-array", None),
        unrun=f"on {device}, its native probe diverged from the expected output\nComponent 0 is -1685.75, expected -1695.75.",
    )
    output = replace(
        vertex,
        feature=replace(vertex.feature, name="point-size", category="graphics"),
        unrun=f"on {device}, the translation did not run (invalid)\nERROR: 0:7: bad expression",
    )
    (old,) = _scan(scalar).findings
    registered = Issue(8, old.key, "open", old.title, old.body, old.labels)
    scan = _scan(vertex, scalar, output)
    assert not any(f.previous for f in scan.findings)
    actions, _ = engine.plan([scan], [registered])
    new, updated = sorted(actions, key=lambda a: a.kind)
    assert new.kind == "create" and new.key == f"pair-check/glsl/runtime/{device}"
    assert items_of(new.body) == {f"runtime/{device}/webgl/glsl/graphics/point-size"}
    assert (
        updated.kind == "edit" and updated.number == 8 and updated.key == registered.key
    )
    assert "vertex feedback and scalar results" in updated.body
    assert items_of(updated.body) == items_of(old.body) | {
        f"runtime/{device}/webgl/glsl/stage/vertex"
    }
    active = engine.applied([registered], [(new, 9, 9), (updated, 8, 8)])
    assert not engine.plan([scan], active)[0]
    # A complete vertex draw alone cannot clear either other probe.
    assert not engine.plan([_scan(_draw(target, native=False))], active)[0]
    reasons = report._pairs([vertex], [], True)
    reasons[0]["features"][0]["unrun"].append(
        f"on {device}, incomplete native readback"
    )
    mixed = probes.matrix({"pairs": reasons}, "o/r")
    assert not any(f.key == registered.key for f in mixed.findings)
