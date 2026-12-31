"""One HLSL score, with independently actionable Vulkan and WARP checks."""

import pytest

from tools.coverage import execution, issues, report
from tools.tracker import engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage, probes, runtime

from .issue_cases import backend_row, coverage_report, feature_entry, issues_after

_VK = "vulkan-lavapipe"
_WARP = "d3d12-warp"


def _run(device, verdict):
    feature = feature_entry("round", "supported")
    if verdict in ("rejected", "diverged"):
        message = execution.REJECTED if verdict == "rejected" else execution.DIVERGED
        feature.update(
            outcome="wrong",
            detail=f"on {device}, the translation {message}\nMismatch on {device}",
        )
    if verdict == "timeout":
        feature["runtime_failures"] = {device: "timeout"}
        feature["unrun"] = [
            f"on {device}, the translation did not run (timeout)\nDispatch timed out"
        ]
    if verdict == "native":
        feature["unrun"] = [
            f"on {device}, its native probe did not run (invalid)\nRejected source"
        ]
    if verdict in ("rejected", "diverged", "passed"):
        feature["runtime"] = device
    row = backend_row("hlsl", "input", [feature])
    ran = "runtime" in feature
    row.update(
        executes=True,
        executed=int(ran),
        runtime=device if ran else "",
        executions={device: 1} if ran else {},
        validator="dxc",
    )
    return dict(
        coverage_report(row),
        schema=report.SCHEMA,
        commit="d" * 40,
        sources={},
        validators={"dxc": "1"},
    )


def _merged(vulkan, warp):
    extra = dict(_run(_WARP, warp), execution_only=True)
    merged = report.merge([extra, _run(_VK, vulkan)])
    return report.loads(report.dumps(merged))


def _row(data):
    return next(r for r in data["backends"] if r["language"] == "hlsl")


def _bugs(actions):
    return {
        issues.device_check(a.body.partition("```text\n")[2])[1]: a
        for a in actions
        if a.key.startswith("wrong/")
    }


def test_two_failures_share_one_denominator_and_reconcile_independently():
    data = _merged("diverged", "rejected")
    row = _row(data)
    assert row["executed"] == row["counts"]["wrong"] == 1
    assert row["score"] == 0 and row["executions"] == {_VK: 1, _WARP: 1}
    assert len(row["features"]) == 1
    actions = issues.plan(data, [])
    bugs = _bugs(actions)
    assert set(bugs) == {_VK, _WARP}
    for device, bug in bugs.items():
        assert f"Mismatch on {device}" in bug.body
        assert f"--runtimes {device}" in bug.body
    previous = issues_after(actions)
    linked = issues.plan(data, previous)
    assert len(linked) == 1 and linked[0].kind == "edit"
    assert linked[0].body.count("- [ ] `round` wrong") == 1
    assert all(
        f"#{issue.number}" in linked[0].body
        for issue in previous
        if issue.key.startswith("wrong/")
    )
    previous = issues_after(linked, previous)
    assert issues.plan(data, previous) == []
    for fixed, updated in (
        (_VK, _merged("passed", "rejected")),
        (_WARP, _merged("diverged", "passed")),
    ):
        changes = issues.plan(updated, previous)
        assert [(a.kind, a.key) for a in changes if a.key.startswith("wrong/")] == [
            ("close", bugs[fixed].key)
        ]
    unknown = _merged("diverged", "missing")
    assert not [a for a in issues.plan(unknown, previous) if a.kind == "close"]
    assert "runtime_verdicts" not in _row(unknown)["features"][0]
    healthy = _merged("passed", "passed")
    assert "runtime_verdicts" not in _row(healthy)["features"][0]
    assert {a.key for a in issues.plan(healthy, previous) if a.kind == "close"} == {
        issue.key for issue in previous
    }


@pytest.mark.parametrize("other", ["timeout", "native"])
@pytest.mark.parametrize("device", [_VK, _WARP])
def test_no_verdict_stays_visible_beside_a_wrong_result(device, other, monkeypatch):
    def data(state):
        return (
            _merged("diverged", state)
            if device == _WARP
            else _merged(state, "diverged")
        )

    broken = data(other)
    # A direct execution report must match the checkout measured by its job.
    monkeypatch.setenv("GITHUB_SHA", broken["commit"])
    row = _row(broken)
    assert row["counts"]["wrong"] == row["executed"] == 1
    assert device not in row["executions"]

    def scans(entry):
        return [probes.rows(entry, "o/r"), *runtime.scan(entry, "o/r")]

    (action,), deferred = engine.plan(scans(broken), [])
    assert not deferred
    if other == "timeout":
        assert action.key == f"runtime/row/hlsl/input/{device}"
        assert "Dispatch timed out" in action.body
    else:
        assert action.key == f"probe/hlsl/runtime/{device}"
        assert "Rejected source" in action.body
    existing = engine.applied([], [(action, 1, 1)])
    for unverified in (broken, data("missing")):
        assert engine.plan(scans(unverified), existing) == ([], 0)
    (close,), deferred = engine.plan(scans(data("passed")), existing)
    assert not deferred and close.kind == "close" and close.key == action.key
    previous = issues_after(issues.plan(data("rejected"), []))
    assert not [a for a in issues.plan(broken, previous) if a.kind == "close"]
    if other == "timeout":
        monkeypatch.setenv("GITHUB_SHA", "e" * 40)
        assert engine.plan(scans(broken), []) == ([], 0)
        assert engine.plan(scans(data("passed")), existing) == ([], 0)


@pytest.mark.parametrize(
    "broken", ["legacy", "mislabelled", "malformed", "missing", "counters", "conflict"]
)
def test_ambiguous_evidence_cannot_resolve_or_invent_a_second_device_bug(broken):
    both = _merged("diverged", "rejected")
    previous = issues_after(issues.plan(both, []))
    data = _merged("diverged", "passed")
    row = _row(data)
    feature = row["features"][0]
    if broken == "legacy":
        feature.pop("runtime_verdicts", None)
    elif broken == "mislabelled":
        feature["runtime_verdicts"][_WARP] = feature["detail"]
    elif broken == "malformed":
        feature["runtime_verdicts"][_WARP] = None
    elif broken == "missing":
        del feature["runtime_verdicts"][_WARP]
    elif broken == "counters":
        row["executions"][_WARP] = 0
    else:
        feature["unrun"] = [f"on {_WARP}, absent"]
    assert not list(report.successful_executions(row))
    assert not [a for a in issues.plan(data, previous) if a.kind in {"close", "create"}]


def test_the_same_device_diagnostic_on_a_matrix_target_is_not_another_issue():
    data = report.merge(
        [
            _run(_WARP, "rejected"),
            dict(_run(_VK, "diverged"), execution_only=True),
        ]
    )
    assert set(_bugs(issues.plan(data, []))) == {_VK, _WARP}
    row = _row(data)
    feature = row["features"][0]
    secondary = feature["runtime_verdicts"][_VK]
    duplicate = feature_entry("round", "wrong", detail=secondary)
    cell = {"source": "hlsl", "target": "slang", "features": [duplicate]}
    data["pairs"] = [cell]
    assert not coverage.own_gaps(data)
    duplicate["detail"] = secondary.replace(_VK, "other-device")
    assert coverage.own_gaps(data) == [(cell, duplicate)]


def test_partial_reruns_keep_every_outstanding_native_check():
    def scan(state):
        data = _merged("diverged", state)
        row = _row(data)
        # An independent shader still needs a native check on this device.
        other = _row(_run(_WARP, "native"))["features"][0]
        row["features"].append({**other, "name": "floor"})
        row["counts"]["supported"] += 1
        row["score"] = 50.0
        return [probes.rows(data, "o/r")]

    (first,), _ = engine.plan(scan("native"), [])
    previous = engine.applied([], [(first, 1, 1)])
    prefix = f"runtime/{_WARP}/hlsl/input/function/"
    assert items_of(first.body) == {prefix + "floor", prefix + "round"}
    (pending,), _ = engine.plan(scan("missing"), previous)
    assert pending.kind == "edit" and items_of(pending.body) == items_of(first.body)
    (remaining,), _ = engine.plan(scan("passed"), previous)
    assert remaining.kind == "edit" and items_of(remaining.body) == {prefix + "floor"}


def test_do_not_reassign_a_recovered_bug_to_the_other_runtime():
    first = _merged("diverged", "passed")
    existing = issues_after(issues.plan(first, []))
    (original,) = (i for i in existing if i.key.startswith("wrong/"))
    changed = _merged("passed", "rejected")
    actions = issues.plan(changed, existing)
    assert [a.key for a in actions if a.kind == "close"] == [original.key]
    (new,) = (a for a in actions if a.kind == "create")
    assert new.key != original.key and f"on {_WARP}," in new.body


def test_no_second_device_proof_from_uncounted_or_static_errors():
    linux = _run(_VK, "diverged")
    windows = _run(_WARP, "rejected")
    _row(windows).pop("executions")
    partial = report._with_executions(_row(linux), _row(windows))
    assert "runtime_verdicts" not in partial["features"][0]
    assert not list(report.successful_executions(partial))
    assert len(issues.grouped(partial)) == 1
    static = _row(linux)
    static["features"][0].update(detail="DXC rejected this translation", runtime="")
    static.update(executed=0, executions={}, runtime="")
    assert report._with_executions(static, _row(_run(_WARP, "timeout"))) == static


def _guarded(device, *, outcome="withheld"):
    """Compiler accepted each module. Only the native shader was safe to dispatch."""
    from tools.coverage.model import VOID, Feature, Result, Signature

    data = _run(device, "missing" if outcome == "withheld" else outcome)
    row = _row(data)
    feature = row["features"][0]
    name = "AllMemoryBarrierWithGroupSync"
    feature.update(name=name, group="intrinsics")
    if outcome == "withheld":
        original = Result(
            Feature(
                "hlsl",
                "function",
                name,
                Signature(VOID, ()),
                group="intrinsics",
                crossgl=name,
            ),
            "input",
            "supported",
        )
        source = dict(
            outcome="preserved",
            case="00000-native",
            runtime=device,
            execution={"status": "executed", "runtime": device},
            numericalMatch=True,
            inputUnchanged=True,
            outputGuardIntact=True,
            dxilBarrier=True,
        )
        vulkan = device == _VK
        other = (
            None
            if vulkan
            else dict(
                outcome="withheld",
                case="00000-translated",
                runtime=_WARP,
                dxilBarrier=False,
            )
        )
        loss = execution._judge(
            original,
            source,
            other,
            {},
            False,
            execution.LOST_BARRIER if vulkan else "",
            vulkan,
            None,
            None,
            0,
        )
        assert loss.outcome == "wrong" and not loss.runtime
        feature.update(report._verdict(loss))
        row.update(report._score([loss]))
    return data


def _guard_merge(device, other, *, swap=False):
    peer = _WARP if device == _VK else _VK
    base = _guarded(device)
    extra = _guarded(peer, outcome=other)
    if swap:
        base, extra = extra, base
    return report.loads(
        report.dumps(report.merge([dict(extra, execution_only=True), base]))
    )


@pytest.mark.parametrize("device", [_VK, _WARP])
@pytest.mark.parametrize("swap", [True, False])
def test_a_withheld_translation_counts_its_gap_and_only_real_comparisons(device, swap):
    peer = _WARP if device == _VK else _VK
    data = _guard_merge(device, "passed", swap=swap)
    row = _row(data)
    assert row["executed"] == row["counts"]["wrong"] == 1 and row["score"] == 0
    assert row["executions"] == {peer: 1}
    assert [d for _, d in report.successful_executions(row)] == [peer]
    actions = issues.plan(data, [])
    assert set(_bugs(actions)) == {device}
    original = issues_after(actions)
    for other in ("passed", "missing", "native", "timeout"):
        replay = _guard_merge(device, other, swap=swap)
        assert not [
            a for a in issues.plan(replay, original) if a.kind in {"close", "create"}
        ]
    both = _guard_merge(device, "withheld", swap=swap)
    row = _row(both)
    assert row["counts"]["wrong"] == 1 and not row["executed"] and not row["executions"]
    assert not list(report.execution_verdicts(row))
    repeated = issues.plan(both, [])
    assert set(_bugs(repeated)) == {device, peer}
    previous = issues_after(repeated)
    changes = issues.plan(data, previous)
    assert [a.key for a in changes if a.kind == "close"] == [_bugs(repeated)[peer].key]
    changed = _guard_merge(device, "diverged", swap=swap)
    assert _row(changed)["executions"] == {peer: 1}
    assert set(_bugs(issues.plan(changed, []))) == {device, peer}


@pytest.mark.parametrize("device", [_VK, _WARP])
@pytest.mark.parametrize("other", ["native", "timeout"])
@pytest.mark.parametrize("swap", [True, False])
def test_a_missing_check_survives_beside_a_withheld_shader(
    monkeypatch, device, other, swap
):
    peer = _WARP if device == _VK else _VK
    data = _guard_merge(device, other, swap=swap)
    monkeypatch.setenv("GITHUB_SHA", data["commit"])

    def checks(archive):
        return [probes.rows(archive, "o/r"), *runtime.scan(archive, "o/r")]

    (issue,), remaining = engine.plan(checks(data), [])
    assert not remaining
    assert issue.key == (
        f"probe/hlsl/runtime/{peer}"
        if other == "native"
        else f"runtime/row/hlsl/input/{peer}"
    )
    current = engine.applied([], [(issue, 1, 1)])
    for trial in (data, _guard_merge(device, "missing", swap=swap)):
        assert engine.plan(checks(trial), current) == ([], 0)
    (completed,), remaining = engine.plan(
        checks(_guard_merge(device, "passed", swap=swap)), current
    )
    assert not remaining and completed.kind == "close" and completed.key == issue.key
    assert set(_bugs(issues.plan(data, []))) == {device}
    assert not _row(data)["executions"] and not _row(data)["executed"]


def test_missing_or_contradictory_evidence_cannot_add_a_withheld_failure():
    extra = _row(_guarded(_WARP))
    healthy = _row(_guarded(_VK, outcome="passed"))
    feature = extra["features"][0]
    for changes in (
        {"withheld": []},
        {"withheld": [_VK]},
        {"withheld": [_WARP, _WARP]},
        {"withheld": True},
        {"withheld": [{}]},
        {"outcome": "supported"},
        {"detail": "static validation failure"},
        {"detail": f"on {_WARP}, the translation {execution.DIVERGED}"},
        {"runtime_failures": {_WARP: "timeout"}},
        {"unrun": [f"on {_WARP}, missing"]},
    ):
        altered = dict(extra, features=[feature | changes])
        assert report._with_executions(healthy, altered) == healthy
    for change in (
        {"executed": True},
        {"executed": 1},
        {"executes": False},
        {"executions": {_WARP: 1}},
    ):
        assert report._with_executions(healthy, extra | change) == healthy
    # Old wrong reports without a marker retain their original diagnostic, never a second device.
    legacy = dict(
        extra, features=[{k: v for k, v in feature.items() if k != "withheld"}]
    )
    assert report._with_executions(healthy, legacy) == healthy
    assert report._with_executions(legacy, healthy) == legacy


def test_a_native_only_row_can_have_no_execution_counts_at_all():
    # The producer omits these optional fields when no comparison ran.
    extra = _row(_guarded(_WARP))
    extra.pop("executions")
    extra.pop("runtime")
    base = _row(_guarded(_VK, outcome="passed"))
    merged = report._with_executions(base, extra)
    assert merged["executions"] == {_VK: 1}
    assert merged["counts"]["wrong"] == 1
    ((rejected, device),) = report.execution_failures(merged)
    assert device == _WARP and rejected["withheld"] == [_WARP]
    assert not rejected.get("runtime")
    assert list(report.execution_verdicts(merged)) == list(
        report.successful_executions(merged)
    )


@pytest.mark.parametrize(
    "damage", ["marker", "conflict", "unsupported", "truncated", "device", "missing"]
)
def test_a_damaged_native_only_verdict_cannot_establish_a_second_result(damage):
    pair = _guard_merge(_WARP, "withheld")
    existing = issues_after(issues.plan(pair, []))
    single = _guard_merge(_WARP, "passed")
    row = _row(single)
    feature = row["features"][0]
    verdicts = feature["runtime_verdicts"]
    if damage == "marker":
        del feature["withheld"]
    elif damage == "conflict":
        feature["withheld"].append(_VK)
    elif damage == "unsupported":
        verdicts[_WARP] = "supported"
    elif damage == "truncated":
        feature["detail"] = verdicts[_WARP] = feature["detail"].splitlines()[0]
    elif damage == "device":
        verdicts[_WARP] = verdicts[_WARP].replace(_WARP, _VK)
    else:
        del verdicts[_VK]
    assert not list(report.successful_executions(row))
    assert not [
        a for a in issues.plan(single, existing) if a.kind in {"close", "create"}
    ]
