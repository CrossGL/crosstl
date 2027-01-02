"""A Vulkan reference failure leaves its WebGL target unmeasured."""

from dataclasses import replace

from tools.coverage import report
from tools.coverage import webgl_from_vulkan as host
from tools.coverage import webgl_pairs
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import coverage, probes


def _row(language, name, *, source=True, target=False):
    feature = Feature(
        language, webgl_pairs.FRAGMENTS[name], name, None, stage="fragment"
    )
    row = Result(feature, "pair", "supported", into="webgl")
    plane = int(name == "multiple-render-targets")
    native = dict(
        outcome="diverged" if source else "preserved",
        numericalMatch=not source,
        execution={
            "status": "executed",
            "runtime": host.DEVICES[0],
            "device": "llvmpipe",
        },
        comparison={
            "reason": (
                f"color {plane} pixel (3, 3) component 3: expected 0x3f800000, observed 0x40000000"
            )
        },
    )
    words = host._expected(name)
    if target:
        words[-1] = 0x40000000
    reply = {"words": words}
    if name in ("discard", "front-facing", "flat-interpolation", "fragment-coordinate"):
        reply["quad"] = host._expected(name, quad=True)
    return host._judge(row, native, "Chromium WebGL 2.0 SwiftShader", reply)


def _report(rows):
    return {"backends": [], "pairs": report._pairs(list(rows), [], True)}


def _scan(rows):
    return probes.matrix(_report(rows), "o/r")


def _targets(rows):
    return [
        f for f in coverage.matrix(_report(rows), "o/r").findings if not f.structural
    ]


def test_vulkan_sources_are_distinct_and_need_their_exact_webgl_recoveries():
    rows = sorted((lang, name) for lang in host.LANGUAGES for name in host.NAMES)
    failures = [_row(*pair) for pair in rows]
    joint = [_row(*pair, target=True) for pair in rows]
    good = [_row(*pair, source=False) for pair in rows]
    bad_target = [_row(*pair, source=False, target=True) for pair in rows]
    scan = _scan(failures)
    findings = {item.key: item for item in scan.findings}
    assert len(findings) == len(scan.findings) == 4
    assert _scan(joint).findings == scan.findings
    assert not _targets(failures) and not _targets(joint)
    assert not _scan(bad_target).findings
    (target,) = _targets(bad_target)
    assert (
        target.key.startswith("matrix/webgl/")
        and len(items_of(target.body)) == len(rows) == 24
    )
    width = len(host.NAMES)
    for n in range(0, len(rows), width):
        source = rows[n][0]
        finding = findings[f"pair-check/{source}/runtime/{host.RUNTIME}"]
        assert "WebGL translation remains unmeasured" in finding.body
        assert (
            f"--runtimes {host.RUNTIME}" in finding.body
            and "--backend webgl" in finding.body
        )
        assert items_of(finding.body) == {
            f"runtime/{host.RUNTIME}/{source}/webgl/{webgl_pairs.FRAGMENTS[name]}/{name}"
            for name in host.NAMES
        }
        issue = Issue(
            n + 1, finding.key, "open", finding.title, finding.body, finding.labels
        )
        for later in (
            failures[n : n + width],
            joint[n : n + width],
            good[n : n + 1],
            [replace(r, runtime="") for r in good],
            [replace(r, runtime=host.DEVICES[0]) for r in good],
            [replace(r, runtime=host.DEVICES[1]) for r in good],
        ):
            assert not engine.plan([_scan(later)], [issue])[0]
        unresolved = [*good[n : n + width - 1], failures[n + width - 1]]
        (edit,) = engine.plan([_scan(unresolved)], [issue])[0]
        assert edit.kind == "edit" and edit.key == issue.key
        pending = engine.applied([issue], [(edit, issue.number, issue.id)])
        assert not engine.plan([_scan([good[n]])], pending)[0]
        (close,) = engine.plan([_scan([good[n + width - 1]])], pending)[0]
        assert close.kind == "close" and close.key == issue.key


def test_unverified_vulkan_origin_cannot_file_a_shader_failure():
    failed = _row("hlsl", "multiple-render-targets")
    reason = failed.unrun
    assert "color 1 pixel" in reason
    for old, new in (
        (host.RUNTIME, host.DEVICES[1]),
        ("hlsl", "slang"),
        ("multiple-render-targets", "fragment"),
        ("color 1", "color 2"),
        ("pixel (3,", "pixel (4,"),
        ("component 3", "component 1"),
        ("expected 0x3f800000", "expected 0x40400000"),
        ("0x40000000", "0x3f800000"),
        ("native probe", "the translation"),
    ):
        assert old in reason
        assert not _scan([replace(failed, unrun=reason.replace(old, new))]).findings
    for fields in (
        {"validator": "dxc"},
        {"validation_timeout": True},
        {"runtime": host.RUNTIME},
        {"withheld": "unverified"},
        {"unrun": [reason, "other"]},
        {"runtime_failures": {host.RUNTIME: "wrong"}},
    ):
        data = _report([failed])
        data["pairs"][0]["features"][0].update(fields)
        assert not probes.matrix(data, "o/r").findings


def test_discard_requires_the_exact_original_depth_and_draw_for_attribution():
    row = _row("glsl", "discard")
    reason = row.unrun.replace(
        "color 0 pixel (3, 3) component 3: expected 0x3f800000, observed 0x40000000",
        "depth pixel (0, 0): expected 0x3f800000, observed 0x3ec00000",
    )
    failed = replace(row, unrun=reason)
    (finding,) = _scan([failed]).findings
    assert finding.key == f"pair-check/glsl/runtime/{host.RUNTIME}"
    assert "depth pixel (0, 0)" in finding.body
    assert not _targets([failed])
    for before, after in [
        ("(0, 0)", "(2, 0)"),
        ("(0, 0)", "(0, 4)"),
        ("depth", "color"),
        ("0x3ec00000", "0x3f800000"),
        ("glsl discard", "slang discard"),
        ("native probe", "the translation"),
    ]:
        assert before in reason
        assert not _scan([replace(row, unrun=reason.replace(before, after))]).findings
    (wrong,) = _targets([_row("glsl", "discard", source=False, target=True)])
    issue = Issue(1, wrong.key, "open", wrong.title, wrong.body, wrong.labels)
    assert not engine.plan([coverage.matrix(_report([failed]), "o/r")], [issue])[0]
    passed = coverage.matrix(_report([_row("glsl", "discard", source=False)]), "o/r")
    (close,) = engine.plan([passed], [issue])[0]
    assert close.kind == "close"
