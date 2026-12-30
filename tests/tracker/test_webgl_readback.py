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
    # A legal output reference recovers only the output. A rejection of
    # the original WebGL source still belongs to the same open issue.
    (edit,) = engine.plan([_scan(failures[0], passed[1])], [issue])[0]
    assert edit.kind == "edit" and edit.key == issue.key
    assert items_of(edit.body) == {
        f"runtime/{webgl.RUNTIME}/webgl/input/control-flow/struct-conditional"
    }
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


def test_a_failed_browser_reference_needs_the_same_measured_pair_to_close():
    from tools.coverage import webgl_pairs

    feature = Feature("webgl", "control-flow", "struct-conditional", None)
    runtime = webgl_pairs.device("gles")
    row = Result(feature, "pair", "supported", into="gles")
    invalid = replace(
        row,
        unrun=f"on {runtime}, its native probe did not run (invalid)\n{_DIAGNOSTIC}",
    )

    def matrix(r, diagnosed=None):
        return probes.matrix(
            {"pairs": report._pairs([r], [], True)}, "o/r", diagnosed=diagnosed
        )

    def function(name):
        return replace(invalid, feature=Feature("webgl", "function", name, None))

    (vector,) = matrix(function("isnan")).findings
    assert items_of(vector.body) == {f"runtime/{runtime}/webgl/gles/function/isnan"}
    params = replace(
        invalid, feature=Feature("webgl", "resource", "uniform-array", None)
    )
    (block,) = matrix(params).findings
    assert items_of(block.body) == {
        f"runtime/{runtime}/webgl/gles/resource/uniform-array"
    }
    texture = replace(params, feature=replace(params.feature, name="texture-cube"))
    (resource,) = matrix(texture).findings
    assert items_of(resource.body) == {
        f"runtime/{runtime}/webgl/gles/resource/texture-cube"
    }
    (sampler,) = matrix(function("textureGrad")).findings
    assert items_of(sampler.body) == {
        f"runtime/{runtime}/webgl/gles/function/textureGrad"
    }
    (offset,) = matrix(function("textureOffset")).findings
    assert items_of(offset.body) == {
        f"runtime/{runtime}/webgl/gles/function/textureOffset"
    }
    (derivative,) = matrix(function("dFdx")).findings
    assert items_of(derivative.body) == {f"runtime/{runtime}/webgl/gles/function/dFdx"}
    coords = replace(
        invalid,
        feature=Feature(
            "webgl", "graphics", "fragment-coordinate", None, stage="fragment"
        ),
    )
    (graphics,) = matrix(coords).findings
    assert items_of(graphics.body) == {
        f"runtime/{runtime}/webgl/gles/graphics/fragment-coordinate"
    }
    assert not matrix(
        replace(coords, feature=replace(coords.feature, category="function"))
    ).findings
    vertex = replace(
        invalid,
        feature=Feature("webgl", "graphics", "instance-index", None, stage="vertex"),
    )
    (feedback,) = matrix(vertex).findings
    assert items_of(feedback.body) == {
        f"runtime/{runtime}/webgl/gles/graphics/instance-index"
    }
    assert not matrix(
        replace(vertex, feature=replace(vertex.feature, name="invariant-position"))
    ).findings
    (math,) = matrix(function("acos")).findings
    assert items_of(math.body) == {f"runtime/{runtime}/webgl/gles/function/acos"}
    for name in ("mix", "clamp"):
        assert not matrix(function(name)).findings
    (finding,) = matrix(invalid).findings
    assert finding.key == f"pair-check/webgl/runtime/{runtime}"
    assert items_of(finding.body) == {
        f"runtime/{runtime}/webgl/gles/control-flow/struct-conditional"
    }
    assert f"--runtimes {runtime}" in finding.body
    issue = Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)
    for other in (
        replace(row, runtime=webgl.RUNTIME),
        replace(row, runtime="opengles-llvmpipe"),
        replace(row, runtime=webgl_pairs.device("glsl")),
        replace(invalid, unrun="missing browser"),
        replace(invalid, unrun=invalid.unrun.replace(_DIAGNOSTIC, "missing driver")),
    ):
        check = matrix(other)
        assert not check.findings and not engine.plan([check], [issue])[0]
    recovered = matrix(replace(row, runtime=runtime))
    assert [plan.kind for plan in engine.plan([recovered], [issue])[0]] == ["close"]

    # One native compiler rejection in a row and a generated pair is one finding.
    direct = replace(
        invalid,
        into="",
        direction="input",
        unrun=invalid.unrun.replace(runtime, webgl.RUNTIME),
    )
    diagnosed = set()
    measured = report.build([direct], ["webgl"], ["input"], execute=True)
    assert probes.rows(measured, "o/r", diagnosed=diagnosed).findings
    assert not matrix(invalid, diagnosed).findings
