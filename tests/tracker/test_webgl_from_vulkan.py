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
    return host._judge(row, native, "Chromium WebGL 2.0 SwiftShader", {"words": words})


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
    assert target.key.startswith("matrix/webgl/") and len(items_of(target.body)) == 8
    for n in range(0, 8, 2):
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
            failures[n : n + 2],
            joint[n : n + 2],
            good[n : n + 1],
            [replace(r, runtime="") for r in good],
            [replace(r, runtime=host.DEVICES[0]) for r in good],
            [replace(r, runtime=host.DEVICES[1]) for r in good],
        ):
            assert not engine.plan([_scan(later)], [issue])[0]
        (edit,) = engine.plan([_scan([good[n], failures[n + 1]])], [issue])[0]
        assert edit.kind == "edit" and edit.key == issue.key
        pending = engine.applied([issue], [(edit, issue.number, issue.id)])
        assert not engine.plan([_scan([good[n]])], pending)[0]
        (close,) = engine.plan([_scan([good[n + 1]])], pending)[0]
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
