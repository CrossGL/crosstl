"""The compiler must return a verdict before a timeout or a hidden translation fault can close."""

from copy import deepcopy
from dataclasses import replace

import pytest

from tests.coverage.issue_cases import (
    backend_row,
    coverage_report,
    feature_entry,
    issues_after,
)
from tools.coverage import issues, report, validators
from tools.coverage.model import Feature, Result
from tools.tracker import engine
from tools.tracker.model import Issue, items_of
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


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_missing_validator_needs_the_same_compiler_even_after_an_early_translation_exit(
    matrix,
    newline,
):
    """A missing target checker can be masked when the translator exits first."""
    run = probes.matrix if matrix else probes.rows
    key = "pair-check/nvcc" if matrix else "probe/cuda/validator"
    route = "spirv/cuda" if matrix else "cuda/output"

    def scan(*entries, validator="nvcc"):
        data = _report(*entries, matrix=matrix)
        row = data["pairs" if matrix else "backends"][0]
        if not validator:
            del row["validator"]
        return run(report.loads(report.dumps(data)), "o/r")

    setup = feature_entry("add", "untested", detail="nvcc is not installed")
    missing = scan(setup)
    (finding,) = missing.findings
    expected = f"validator/nvcc/{route}/function/add"
    assert finding.key == key and items_of(finding.body) == {expected}
    assert "time limit" not in finding.body
    old = _open(finding)
    # An existing issue used the route alone before missing checkers shared timeout evidence.
    legacy = replace(
        old, body=old.body.replace("validator/nvcc/", "").replace("\n", newline)
    )
    assert engine.plan([missing], [old]) == ([], 0)
    passed = feature_entry("add", "supported")
    for partial in (
        scan(),
        scan(feature_entry("add", "refused")),
        scan(feature_entry("add", "wrong", detail="TypeError: translation failed")),
        scan(feature_entry("add", "untested")),
        scan(feature_entry("add", "supported", "type")),
        scan(passed, validator=None),
        scan(dict(passed, validator="other")),
        scan(dict(passed, rejected=True)),
        scan(dict(passed, validation_timeout="nvcc")),
        scan(passed, feature_entry("add", "refused")),
    ):
        for issue in (old, legacy):
            assert engine.plan([partial], [issue]) == ([], 0)

    for issue in (old, legacy):
        (action,), deferred = engine.plan([scan(passed)], [issue])
        assert not deferred and action.kind == "close" and action.key == key
        done = engine.applied([issue], [(action, 1, 1)])
        assert engine.plan([scan(passed)], done) == ([], 0)

    # A timeout is a change to the same outage, never a second affected probe.
    for issue in (old, legacy):
        for current in (scan(_timeout("add")), missing):
            (edit,), deferred = engine.plan([current], [issue])
            assert not deferred and edit.kind == "edit" and edit.key == key
            assert items_of(edit.body) == {expected}
            [issue] = engine.applied([issue], [(edit, 1, 1)])
            assert engine.plan([current], [issue]) == ([], 0)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_mixed_setup_keeps_construction_and_compiler_failures_independent(newline):
    missing = feature_entry("add", "untested", detail="nvcc is not installed")
    rejected = feature_entry(
        "other", "untested", detail="the probe itself is rejected: invalid argument"
    )
    scan = probes.rows(_report(missing, rejected), "o/r")
    (finding,) = scan.findings
    issue = _open(finding)
    checker = "validator/nvcc/cuda/output/function/add"
    assert items_of(issue.body) == {checker, "cuda/output/function/other"}
    assert engine.plan([scan], [issue]) == ([], 0)
    legacy = replace(
        issue, body=issue.body.replace("validator/nvcc/", "").replace("\n", newline)
    )
    (upgrade,), _ = engine.plan([scan], [legacy])
    assert upgrade.kind == "edit" and items_of(upgrade.body) == items_of(issue.body)
    assert engine.plan([scan], engine.applied([legacy], [(upgrade, 1, 1)])) == ([], 0)
    measured = feature_entry("other", "supported")
    partial = probes.rows(_report(missing, measured), "o/r")
    (edit,), deferred = engine.plan([partial], [issue])
    assert not deferred and edit.kind == "edit" and items_of(edit.body) == {checker}
    updated = engine.applied([issue], [(edit, 1, 1)])
    assert engine.plan([partial], updated) == ([], 0)
    assert engine.plan([probes.rows(_report(measured), "o/r")], updated) == ([], 0)
    (closed,), _ = engine.plan(
        [probes.rows(_report(feature_entry("add", "supported")), "o/r")], updated
    )
    assert closed.key == issue.key and closed.kind == "close"


def test_two_targets_using_one_checker_need_separate_shader_verdicts():
    feature = Feature("hlsl", "function", "sqrt", None)

    def scan(*targets):
        results = [
            Result(
                feature,
                report.PAIR,
                "untested" if detail else "supported",
                detail,
                into=target,
            )
            for target, detail in targets
        ]
        return probes.matrix(
            {"pairs": report._pairs(results, [], execute=False)}, "o/r"
        )

    missing = "glslangValidator is not installed"
    gaps = scan(("glsl", missing), ("gles", missing))
    (finding,) = gaps.findings
    assert finding.key == "pair-check/glslangValidator"
    assert items_of(finding.body) == {
        f"validator/glslangValidator/hlsl/{target}/function/sqrt"
        for target in ("gles", "glsl")
    }
    old = [_open(finding)]
    assert engine.plan([scan(("gles", missing), ("glsl", missing))], old) == ([], 0)
    assert engine.plan([scan(("gles", ""))], old) == ([], 0)
    (closed,), _ = engine.plan([scan(("glsl", ""), ("gles", ""))], old)
    assert closed.key == finding.key and closed.kind == "close"


def test_only_a_successful_spirv_pipeline_proves_the_assembler_ran(monkeypatch):
    # Exercise the validator's call order offline. Its report names only the last command.
    commands = []
    monkeypatch.setattr(validators, "command", lambda name: (name,))

    def run(args, _folder):
        commands.append(args[0])
        return validators.Verdict(True)

    monkeypatch.setattr(validators, "run", run)
    assert validators.validate("spirv", "").accepted
    assert commands == ["spirv-as", "spirv-val"]


@pytest.mark.parametrize("pair", [False, True])
def test_spirv_outages_name_the_missing_command_and_recover_together(pair):
    def scan(*features):
        row = backend_row("spirv", "output", list(features)) | {
            "validator": "spirv-val"
        }
        if pair:
            return probes.matrix(
                {"pairs": [dict(row, source="glsl", target="spirv")]}, "o/r"
            )
        return probes.rows(coverage_report(row), "o/r")

    checked = feature_entry("sqrt", "supported")
    missing = feature_entry("sqrt", "untested", detail="spirv-as is not installed")
    failed = scan(missing)
    (finding,) = failed.findings
    assert finding.key == ("pair-check/spirv-as" if pair else "probe/spirv/validator")
    route = "glsl/spirv" if pair else "spirv/output"
    marker = f"validator/spirv-as/{route}/function/sqrt"
    assert items_of(finding.body) == {marker}
    current = _open(finding)
    previous = replace(
        current,
        body=current.body.replace("validator/spirv-as/", "").replace("\n", "\r\n"),
    )
    for issue in (current, previous):
        for result in (
            dict(checked, validator="spirv-as"),
            dict(checked, validator="naga"),
            dict(checked, outcome="refused"),
            dict(checked, validation_timeout="spirv-val"),
        ):
            assert engine.plan([scan(result)], [issue]) == ([], 0)
        (close,), _ = engine.plan([scan(checked)], [issue])
        assert close.kind == "close" and close.key == finding.key

    needs_validator = scan(dict(missing, detail="spirv-val is not installed"))
    (action,), _ = engine.plan([needs_validator], [current])
    second = f"validator/spirv-val/{route}/function/sqrt"
    if pair:
        assert action.kind == "create" and action.key == "pair-check/spirv-val"
        assert items_of(action.body) == {second}
    else:
        assert action.kind == "edit" and action.key == finding.key
        assert items_of(action.body) == {marker, second}
    issues_now = engine.applied(
        [current], [(action, 2 if pair else 1, 2 if pair else 1)]
    )
    assert engine.plan([needs_validator], issues_now) == ([], 0)
    closed, _ = engine.plan([scan(checked)], issues_now)
    assert {(a.kind, a.key) for a in closed} == {
        ("close", issue.key) for issue in issues_now
    }
