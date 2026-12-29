"""The compiler must return a verdict before a timeout or a hidden translation fault can close."""

from copy import deepcopy

import pytest

from tests.coverage.issue_cases import (
    backend_row,
    coverage_report,
    feature_entry,
    issues_after,
)
from tools.coverage import issues, report
from tools.tracker import engine
from tools.tracker.model import Issue
from tools.tracker.sources import coverage, probes


def _timeout(name, outcome="wrong"):
    reason = "could not verify the translation: nvcc timed out after 60 s"
    return dict(feature_entry(name, outcome, detail=reason), validation_timeout="nvcc")


def _report(*features, matrix=False):
    row = backend_row("cuda", "output", list(features))
    row["validator"] = "nvcc"
    if not matrix:
        return coverage_report(row)
    return dict(coverage_report(), pairs=[dict(row, source="spirv", target="cuda")])


def _open(finding):
    return Issue(1, finding.key, "open", finding.title, finding.body, finding.labels)


@pytest.mark.parametrize("matrix", [True, False])
def test_validation_gap_needs_a_verdict_for_every_affected_probe(matrix):
    key = "pair-check/nvcc" if matrix else "probe/cuda/validator"
    run = probes.matrix if matrix else probes.rows
    timeout = _report(_timeout("add"), _timeout("other", "untested"), matrix=matrix)
    assert report.loads(report.dumps(timeout)) == timeout
    original = deepcopy(timeout)
    first = run(timeout, "o/r")
    (finding,) = first.findings
    assert finding.key == key
    assert "time limit" in finding.body and "nvcc" in finding.body
    assert timeout == original
    existing = [_open(finding)]
    assert engine.plan([first], existing) == ([], 0)
    passed = feature_entry("add", "supported")
    missing = feature_entry("other", "untested")
    for samples in (
        [passed],
        [passed, missing],
        [passed, feature_entry("other", "refused")],
        [passed, feature_entry("other", "wrong", detail="translation failed")],
        [passed, dict(feature_entry("other", "supported"), validator="another")],
    ):
        partial = run(_report(*samples, matrix=matrix), "o/r")
        assert engine.plan([partial], existing) == ([], 0)
    clean = _report(passed, feature_entry("other", "supported"), matrix=matrix)
    unattributed = deepcopy(clean)
    del unattributed["pairs" if matrix else "backends"][0]["validator"]
    assert engine.plan([run(unattributed, "o/r")], existing) == ([], 0)
    full = run(clean, "o/r")
    (close,), deferred = engine.plan([full], existing)
    assert close.kind == "close" and close.key == key and deferred == 0
    done = engine.applied(existing, [(close, 1, 1)])
    assert engine.plan([full], done) == ([], 0)


def test_timeout_keeps_the_row_gap_without_creating_or_retiring_a_bug():
    timeout = _report(_timeout("add"))
    actions = issues.plan(timeout, [])
    assert not any(action.key.startswith("wrong/") for action in actions)
    assert any("validation pending" in action.body for action in actions)
    rejected = _report(feature_entry("add", "wrong", detail="error: invalid arguments"))
    known = issues_after(issues.plan(rejected, []))
    bug = next(issue for issue in known if issue.key.startswith("wrong/"))
    assert not any(action.key == bug.key for action in issues.plan(timeout, known))
    clean = _report(feature_entry("add", "supported"))
    assert any(
        a.kind == "close" and a.key == bug.key for a in issues.plan(clean, known)
    )


def test_matrix_timeout_does_not_replace_a_previous_rejection_or_hide_a_different_one():
    first = _report(
        feature_entry("add", "wrong", detail="error: invalid arguments"), matrix=True
    )
    cause = next(f for f in coverage.matrix(first, "o/r").findings if not f.structural)
    before = _open(cause)
    gap = _report(_timeout("add"), matrix=True)
    measured = coverage.matrix(gap, "o/r")
    assert all(f.structural for f in measured.findings)
    assert not any(
        action.key == before.key for action in engine.plan([measured], [before])[0]
    )
    # A marker from another compiler, or contradictory evidence of device execution, is not authoritative.
    for disagreement in (
        dict(validation_timeout="dxc"),
        dict(validator="other"),
        dict(runtime="vulkan-lavapipe"),
        dict(validation_timeout=""),
    ):
        other = _report(dict(_timeout("add"), **disagreement), matrix=True)
        assert any(not f.structural for f in coverage.matrix(other, "o/r").findings)
    clean = _report(feature_entry("add", "supported"), matrix=True)
    assert any(
        a.kind == "close" and a.key == before.key
        for a in engine.plan([coverage.matrix(clean, "o/r")], [before])[0]
    )
