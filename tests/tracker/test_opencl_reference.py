"""A blocked OpenCL reference and a faulty GLSL ES translation need different reports."""

from dataclasses import replace

from tools.coverage import gles_from_opencl as forward
from tools.coverage import opencl_from_gles as reverse
from tools.coverage import report
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
from tools.tracker.sources import probes

_DEVICE = forward.RUNTIME
_TARGET = f"pair-check/gles/runtime/{_DEVICE}"
_ITEM = f"runtime/{_DEVICE}/opencl/gles/function/fract"
_PREFIX = f"on {_DEVICE}, its native probe diverged from the expected output\n"
_FAILURE = _PREFIX + (
    "Word 2: expected 0x80000000, got 0x00000000. "
    "OpenCL 3.0 PoCL HSTR: cpu-x86_64-unknown-linux-gnu-haswell."
)


def _row(reason=_FAILURE):
    feature = Feature("opencl", "function", "fract", None, group="math")
    return Result(feature, "pair", "supported", into="gles", unrun=reason)


def _scan(*rows):
    return probes.matrix({"pairs": report._pairs(list(rows), [], True)}, "o/r")


def test_only_the_mixed_pocl_reference_detected_a_zero_sign_difference():
    row = _row()
    for slot in range(4):
        reason = _FAILURE.replace("Word 2", f"Word {slot}")
        if slot < 2:
            reason = reason.replace(
                "0x80000000, got 0x00000000", "0x00000000, got 0x80000000"
            )
        scan = _scan(_row(reason))
        (failure,) = scan.findings
        assert failure.key == _TARGET
        assert "OpenCL C fract zero signs" in failure.title
        assert items_of(failure.body) == {_ITEM}
        assert _ITEM not in scan.observed
        assert (
            "original OpenCL C" in failure.body and "host expectation" in failure.body
        )
        assert "--backend gles --pairs" in failure.body
        assert f"--feature fract --execute --runtimes {_DEVICE}" in failure.body
        assert reason in failure.body

    cells = report._pairs([row], [], True)
    assert cells[0]["executed"] == 0 and cells[0]["counts"]["supported"] == 1
    for reason in (
        _FAILURE.replace("Word 2", "Word 0"),
        _FAILURE.replace("Word 2", "Word 4"),
        _FAILURE.replace("Word 2", "Word 02"),
        _FAILURE.replace("0x80000000", "0x00000000"),
        _FAILURE.replace("0x00000000", "0x00000001"),
        _FAILURE.replace("PoCL", "Mesa"),
        _FAILURE.replace("cpu-", "gpu-"),
        _FAILURE.split(": cpu-")[0] + ": .",
        _FAILURE.split(". OpenCL")[0] + ".",
        _FAILURE + "\nunknown",
    ):
        (other,) = _scan(_row(reason)).findings
        assert other.key == _TARGET and "PoCL returned" not in other.body
    alternate = replace(row, feature=replace(row.feature, name="sqrt"))
    assert "PoCL returned" not in _scan(alternate).findings[0].body
    conflict = f"on {_DEVICE}, the translation did not run (invalid)\nbad instruction"
    for reasons in ([_FAILURE, conflict], [conflict, _FAILURE]):
        cells[0]["features"][0]["unrun"] = reasons
        (other,) = probes.matrix({"pairs": cells}, "o/r").findings
        assert other.key == _TARGET and "PoCL returned" not in other.body


def test_a_measured_original_needs_the_same_route_to_clear_its_report():
    row = _row()
    scan = _scan(row)
    (failure,) = scan.findings
    issue = Issue(7, failure.key, "open", failure.title, failure.body, failure.labels)
    good = replace(row, unrun="", runtime=_DEVICE)
    opposite = replace(
        good,
        into="opencl",
        feature=replace(row.feature, language="gles"),
        runtime=reverse.RUNTIME,
    )
    for other in (
        opposite,
        replace(good, runtime="opencl-pocl"),
        _row("missing driver"),
    ):
        assert not engine.plan([_scan(other)], [issue])[0]
    passed = _scan(good)
    (close,) = engine.plan([passed], [issue])[0]
    assert close.kind == "close"
    # Input and output probes for the same function run a different
    # workload on a single device. Neither can settle the mixed case.
    direct = [
        replace(row, direction=d, into="", unrun="", runtime="opencl-pocl")
        for d in ("input", "output")
    ]
    direct_data = report.build(direct, ["opencl"], ["input", "output"], execute=True)
    direct_scan = probes.rows(direct_data, "o/r")
    assert not direct_scan.findings
    assert not engine.plan([direct_scan, _scan(opposite)], [issue])[0]
    stale = replace(
        issue,
        title=f"Restore GLSL ES matrix comparisons on {_DEVICE}",
        body="Earlier publication\n\n" + issue.body,
    )
    fresh = _scan(_row(_FAILURE.replace("haswell", "skylake-avx512")))
    (edit,) = engine.plan([fresh], [stale])[0]
    assert edit.kind == "edit" and edit.key == _TARGET and edit.number == 7
    assert "OpenCL C" in edit.title and items_of(edit.body) == {_ITEM}
    assert not engine.plan([replace(fresh, create_only=True)], [stale])[0]
    assert "skylake-avx512" in edit.body and "haswell" not in edit.body
    active = engine.applied([stale], [(edit, 7, 1)])
    assert not engine.plan([fresh], active)[0]
    assert engine.plan([passed], active)[0][0].kind == "close"


def test_target_failures_on_the_same_host_keep_their_own_diagnostic():
    row = _row()
    broken = replace(
        row,
        feature=replace(row.feature, name="sqrt"),
        unrun=f"on {_DEVICE}, the translation did not run (invalid)\nbad instruction",
    )
    (source,) = _scan(row).findings
    issue = Issue(7, source.key, "open", source.title, source.body, source.labels)
    for scan in (_scan(row, broken), _scan(broken, row)):
        (finding,) = scan.findings
        assert finding.key == _TARGET
        assert "OpenCL C to GLSL ES" in finding.title
        assert "--feature sqrt" in finding.body and "--feature fract" in finding.body
        assert (
            "--output check.json" in finding.body
            and "--output reference-check.json" in finding.body
        )
        assert _FAILURE in finding.body and broken.unrun in finding.body
        assert items_of(finding.body) == {_ITEM, _ITEM.replace("fract", "sqrt")}
        (edit,) = engine.plan([scan], [issue])[0]
        assert edit.kind == "edit" and edit.number == 7 and edit.key == _TARGET
        active = engine.applied([issue], [(edit, 7, 1)])
        assert not engine.plan([scan], active)[0]
        for bad, good in ((row, broken), (broken, row)):
            partial = _scan(bad, replace(good, runtime=_DEVICE, unrun=""))
            (update,) = engine.plan([partial], active)[0]
            assert (
                update.kind == "edit" and update.number == 7 and update.key == _TARGET
            )
            assert items_of(update.body) == {_ITEM.replace("fract", bad.feature.name)}
            assert bad.unrun in update.body and good.unrun not in update.body
            after = engine.applied(active, [(update, 7, 1)])
            assert not engine.plan([partial], after)[0]


def test_repeated_pocl_reference_does_not_require_another_failure():
    for reason in (_FAILURE, _FAILURE.replace("Word 2", "Word 3")):
        (finding,) = _scan(_row(), _row(reason)).findings
        assert finding.key == _TARGET
        assert "OpenCL C fract zero signs" in finding.title
        assert items_of(finding.body) == {_ITEM}
        assert "--output reference-check.json" not in finding.body
        assert _FAILURE in finding.body
