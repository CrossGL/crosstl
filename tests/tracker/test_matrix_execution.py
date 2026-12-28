"""A matrix result about execution requires evidence for the same feature and runtime."""

from dataclasses import replace

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.coverage import execution, linking
from tools.tracker import engine
from tools.tracker.model import items_marker, items_of
from tools.tracker.sources import coverage

DEVICE = "vulkan-lavapipe"


@pytest.fixture(autouse=True)
def matching(monkeypatch):
    monkeypatch.setattr(coverage.pairs, "keys", lambda rows: {})


def scan(source, *measured, **fields):
    # One *other* feature executed. Older matrix files had totals but omitted per-feature runtimes.
    other = feature_entry("cos", "supported") | {"runtime": DEVICE}
    cell = (
        backend_row(source, "output", [other, *measured])
        | {
            "source": source,
            "target": "rust",
            "executes": True,
            "executed": 1,
            "executions": {DEVICE: 1},
        }
        | fields
    )
    return coverage.matrix(coverage_report() | {"pairs": [cell]}, "o/r")


def failure(name, cause, stand_in=False):
    detail = f"on {DEVICE} as SPIR-V from rust-gpu, the translation {cause}"
    if stand_in:
        detail += (
            f"\n{execution.STAND_IN}, because no opencl probe runs on this runtime."
        )
    return feature_entry(name, "wrong", detail=detail)


def issues(measurement):
    actions, _ = engine.plan([measurement], [])
    return engine.applied([], [(action, n, n) for n, action in enumerate(actions, 1)])


def legacy(issue):
    items = items_of(issue.body)
    plain = {name.removeprefix(f"runtime/{DEVICE}/") for name in items}
    return replace(
        issue, body=issue.body.replace(items_marker(items), items_marker(plain))
    )


def old_summary(measurement):
    parent = issues(measurement)[0]
    return replace(
        parent, body=parent.body.replace(items_marker(items_of(parent.body)) + "\n", "")
    )


@pytest.mark.parametrize("stand_in", [True, False])
def test_only_a_measured_device_mismatch_gets_filing_precedence(stand_in):
    data = failure("sin", execution.DIVERGED, stand_in) | {"runtime": DEVICE}
    totals = dict(executed=2, executions={DEVICE: 2})

    def direct(feature, **fields):
        measured = scan("opencl", feature, **fields)
        (issue,) = (item for item in measured.findings if not item.structural)
        return issue.direct_evidence

    assert direct(data, **totals)
    assert not direct(data)  # This count is already accounted for by the other feature.
    assert not direct(data | {"runtime": ""})
    assert not direct(data | {"runtime_failures": {DEVICE: "timeout"}}, **totals)
    assert not direct(data | {"unrun": [f"on {DEVICE}, unavailable"]}, **totals)
    assert not direct(
        data | {"runtime": "other"}, executed=2, executions={DEVICE: 1, "other": 1}
    )
    assert not direct(
        failure("sin", execution.REJECTED) | {"runtime": DEVICE}, **totals
    )


def test_old_matrix_summary_needs_every_affected_source_and_the_named_gap():
    # The old summaries have per-source counts, and name single refusals in the list below.
    gap = feature_entry(
        "point-coordinate", "refused", detail="unsupported point coordinate"
    )
    parent = old_summary(scan("slang", gap))
    assert not items_of(parent.body)
    assert "Slang `point-coordinate`" in parent.body
    passed = feature_entry("point-coordinate", "supported")
    for partial in (
        scan("gles", passed),  # The failing route is absent.
        scan("slang", feature_entry("sin", "supported")),  # Same score, wrong feature.
        scan(
            "slang", passed | {"outcome": "untested"}, feature_entry("sin", "supported")
        ),
    ):
        assert engine.plan([partial], [parent]) == ([], 0)
    restored = scan("slang", passed)
    [close] = engine.plan([restored], [parent])[0]
    assert close.kind == "close"
    for changed in (
        parent.body.replace("slang-to-rust", "slang-to-metal"),
        parent.body.replace(" | 1 |", " | 0 |"),
        parent.body.replace("| From |", "| Edited |"),
    ):
        assert engine.plan([restored], [replace(parent, body=changed)]) == ([], 0)


def test_partial_run_cannot_migrate_an_old_matrix_summary_and_forget_a_route():
    failure = feature_entry("abs", "wrong", detail="compiler rejected the translation")
    original = scan("glsl", failure, feature_entry("sin", "supported"))
    parent = old_summary(original)
    assert "66.7 % | 1 |" in parent.body
    for partial in (
        scan("glsl", feature_entry("abs", "supported")),  # Two of three measured.
        scan("glsl", failure),
        scan("glsl", failure, feature_entry("sin", "untested")),
        scan(
            "glsl",
            feature_entry("abs", "untested"),
            feature_entry("sin", "supported"),
            feature_entry("new", "supported"),
        ),
        scan("hlsl", failure, feature_entry("sin", "supported")),
    ):
        actions, _ = engine.plan([partial], [parent])
        assert all(a.number != parent.number for a in actions)
        if any(f.key != parent.key for f in partial.findings):
            assert any(a.kind == "create" for a in actions)
    old = replace(parent, body=parent.body.replace("\n", "\r\n"))
    actions, _ = engine.plan([original], [old])
    edit = next(a for a in actions if a.number == parent.number)
    assert edit.kind == "edit"
    assert items_of(edit.body) == {"glsl/rust/abs"}


@pytest.mark.parametrize(
    "source,cause",
    [
        ("opencl", execution.DIVERGED),
        ("hlsl", execution.DIVERGED),
        ("hlsl", execution.REBOUND),
        ("glsl", execution.REJECTED),
    ],
)
def test_successful_execution_of_the_affected_feature_is_required(source, cause):
    original = scan(source, failure("sin", cause, source == "opencl"))
    parent, defect = issues(original)
    assert parent.key == "matrix/rust"
    assert defect.key.startswith("construct/" if source == "opencl" else "matrix/rust/")
    assert (
        items_of(parent.body)
        == items_of(defect.body)
        == {f"runtime/{DEVICE}/{source}/rust/sin"}
    )
    old = legacy(defect)
    assert items_of(old.body) == {f"{source}/rust/sin"}
    compiled = feature_entry("sin", "supported")
    run = compiled | {"runtime": DEVICE}
    for measured in (
        scan(source, compiled),
        scan(source, run),  # Two per-feature verdicts but an aggregate count of one.
        scan(source, run, executes=False),
        scan(source, run, executed=True),
        scan(source, run, executions={}),
        scan(source, run, executions={DEVICE: True}),
        scan(source, run, executions={DEVICE: 2}),
        scan(
            source,
            run | {"runtime": "another-gpu"},
            executed=2,
            executions={DEVICE: 1, "another-gpu": 1},
        ),
        scan(
            source,
            run | {"runtime_failures": {DEVICE: "timeout"}},
            executed=2,
            executions={DEVICE: 2},
        ),
        scan(
            source,
            run | {"unrun": [f"on {DEVICE}, the translation did not run (timeout)"]},
            executed=2,
            executions={DEVICE: 2},
        ),
        scan(source, feature_entry("sin", "untested")),
    ):
        for reports in ([parent, defect], [parent, old]):
            assert engine.plan([measured], reports) == ([], 0)
    restored = scan(source, run, executed=2, executions={DEVICE: 2})
    for reports in ([parent, defect], [parent, old]):
        changes, _ = engine.plan([restored], reports)
        assert [a.kind for a in changes] == ["close", "close"]


def test_partial_migration_keeps_unverified_features_and_includes_new_failures():
    source = "hlsl"
    first, second = (failure(name, execution.REBOUND) for name in ("sin", "abs"))
    parent, defect = issues(scan(source, first, second))
    next_result = scan(
        source,
        feature_entry("sin", "supported"),
        second,
        failure("sqrt", execution.REBOUND),
    )
    changes, waiting = engine.plan([next_result], [parent, legacy(defect)])
    assert not waiting and len(changes) == 2
    for change in changes:
        assert change.kind == "edit"
        assert items_of(change.body) == {
            f"runtime/{DEVICE}/{source}/rust/{name}" for name in ("sin", "abs", "sqrt")
        }
    updated = engine.applied(
        [parent, defect], [(a, a.number, a.number) for a in changes]
    )
    assert engine.plan([next_result], updated) == ([], 0)


def test_compiler_rejections_can_still_recover_without_execution():
    failed = feature_entry("sin", "wrong", detail="compiler rejects output")
    measured = scan("hlsl", failed)
    parent, defect = issues(measured)
    assert items_of(defect.body) == {"hlsl/rust/sin"}
    confirmed = scan("hlsl", feature_entry("sin", "supported"))
    changes, _ = engine.plan([confirmed], [parent, defect])
    assert [a.kind for a in changes] == ["close", "close"]


def test_another_source_or_a_missing_cell_cannot_retire_a_device_issue():
    parent, defect = issues(scan("hlsl", failure("sin", execution.DIVERGED)))
    measured = feature_entry("sin", "supported") | {"runtime": DEVICE}
    for unrelated in (
        scan("glsl", measured, executed=2, executions={DEVICE: 2}),
        scan("hlsl", measured | {"name": "abs"}, executed=2, executions={DEVICE: 2}),
    ):
        assert engine.plan([unrelated], [parent, legacy(defect)]) == ([], 0)


def test_device_issue_with_an_old_body_or_missing_evidence_stays_on_the_original_key():
    _, defect = issues(scan("hlsl", failure("sin", execution.DIVERGED)))
    old = legacy(defect)
    old = replace(old, body=old.body.replace("\n", "\r\n"))
    assert engine.plan([scan("hlsl", feature_entry("sin", "supported"))], [old]) == (
        [],
        0,
    )
    measured = feature_entry("sin", "supported") | {"runtime": DEVICE}
    complete = scan("hlsl", measured, executed=2, executions={DEVICE: 2})
    [closed] = engine.plan([complete], [old])[0]
    assert (closed.kind, closed.number, closed.key) == (
        "close",
        defect.number,
        defect.key,
    )
    unreadable = old.body.replace(items_marker(items_of(old.body)), "")
    assert engine.plan([complete], [replace(old, body=unreadable)]) == ([], 0)
    missing = (
        old.body.replace(f"on {DEVICE} as SPIR-V", "unknown runtime")
        + " --execute --keep probes"
    )
    assert engine.plan([complete], [replace(old, body=missing)]) == ([], 0)


def test_stand_in_replay_selects_the_actual_webgpu_device():
    feature = feature_entry(
        "shared-memory",
        "wrong",
        detail=f"on webgpu-vulkan, the translation {execution.DIVERGED}\n{execution.STAND_IN}.",
    )
    pair = backend_row("cuda", "output", [feature]) | {
        "source": "cuda",
        "target": "wgsl",
    }
    measured = coverage.matrix(coverage_report() | {"pairs": [pair]}, "o/r")
    [issue] = [f for f in measured.findings if f.key == "construct/cuda/shared-memory"]
    assert (
        "--backend wgsl --pairs published/coverage.json --feature shared-memory --runtimes webgpu-vulkan --execute"
        in issue.body
    )
    assert items_of(issue.body) == {"runtime/webgpu-vulkan/cuda/wgsl/shared-memory"}


def test_malformed_device_identifier_does_not_produce_a_replay_command():
    malformed = feature_entry(
        "sqrt",
        "wrong",
        detail=f"on unknown runtime, the translation {execution.DIVERGED}",
    )
    assert coverage._device_replay("hlsl", "wgsl", malformed) == []


def test_matrix_driver_rejection_requires_the_same_feature_to_link_on_the_same_driver():
    device = "opengles-llvmpipe"
    name = "clip-distance"

    def es(feature, **counts):
        return scan("glsl", feature, target="gles", **counts)

    error = f"on {device}, the translation {linking.DRIVER}\ninvalid expression"
    failed = es(feature_entry(name, "wrong", detail=error))
    parent, defect = issues(failed)
    assert (
        items_of(parent.body)
        == items_of(defect.body)
        == {f"linked/{device}/glsl/gles/{name}"}
    )
    assert (
        "--backend gles --pairs published/coverage.json --feature clip-distance"
        in defect.body
    )
    assert "linked" in defect.body and "--execute" not in defect.body
    compiled = feature_entry(name, "supported")
    verified = compiled | {"linked": device}
    for partial in (
        es(compiled),
        es(compiled, linked=1, linker=device),
        es(verified),
        es(verified, linked=True, linker=device),
        es(verified, linked=2, linker=device),
        es(verified, linked=1, linker="another-driver"),
        es(compiled | {"linked": "another-driver"}, linked=1, linker="another-driver"),
        es(verified | {"name": "cull-distance"}, linked=1, linker=device),
    ):
        assert engine.plan([partial], [parent, defect]) == ([], 0)
    restored = es(verified, linked=1, linker=device)
    actions, _ = engine.plan([restored], [parent, defect])
    assert [action.kind for action in actions] == ["close", "close"]
