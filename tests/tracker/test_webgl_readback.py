"""A native WebGL compiler failure belongs to the probe and its actual device."""

from dataclasses import replace

from tools.coverage import report, runner, webgl
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import probes

# Captured while compiling the unmodified struct-conditional probe in Chromium.
_DIAGNOSTIC = (
    "ERROR: 0:21: '?:' : ternary operator is not allowed for structures in ESSL 1.0 and webgl\n"
    "ERROR: 0:22: '?:' : ternary operator is not allowed for structures in ESSL 1.0 and webgl"
)


def _scan(*rows):
    data = report.build(list(rows), ["webgl"], ["input", "output"], execute=True)
    return probes.rows(data, "o/r")


def test_browser_rejection_requires_both_webgl_readbacks_to_recover():
    feature = Feature("webgl", "control-flow", "struct-conditional", None)
    native = runner._row_probe(feature, "webgl").source
    rows = [
        Result(
            feature,
            direction,
            "supported",
            linked="opengles-llvmpipe",
            sources=(native, native),
        )
        for direction in ("input", "output")
    ]
    rejected = [{"rejected": _DIAGNOSTIC}, {"rejected": _DIAGNOSTIC}]
    failures = [webgl._judge(row, "device", rejected) for row in rows]
    assert all(f.outcome == "supported" and not f.runtime for f in failures)
    (finding,) = _scan(*failures).findings
    assert finding.key == "probe/webgl/runtime/webgl2-swiftshader"
    assert items_of(finding.body) == {
        f"runtime/{webgl.RUNTIME}/webgl/{direction}/control-flow/struct-conditional"
        for direction in ("input", "output")
    }
    assert "ternary operator is not allowed" in finding.body
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    passed = [replace(row, runtime=webgl.RUNTIME) for row in rows]
    for reason in (
        "missing browser",
        "browser process timed out",
        "no floating-point framebuffer",
    ):
        no_run = webgl._judge(rows[1], "device", [{"unrun": reason}, {}])
        scan = _scan(passed[0], no_run)
        assert not scan.findings
        assert not engine.plan([scan], [issue])[0]
    (close,) = engine.plan([_scan(*passed)], [issue])[0]
    assert close.kind == "close"
