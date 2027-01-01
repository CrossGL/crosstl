"""Keep runtime and linking bugs open until the affected probes have a comparable verdict."""

from collections import Counter
from dataclasses import replace

import pytest

from tools.coverage import execution, ir, issues, linking

from .issue_cases import backend_row, coverage_report, feature_entry, issues_after

DEVICE = "vulkan-lavapipe"
OTHER = "d3d12-warp"


def _row(*features, direction="output"):
    row = backend_row("hlsl", direction, features)
    runs = Counter(
        device
        for f in features
        for device in f.get("runtime", "").split(", ")
        if device
    )
    row.update(
        executes=True,
        executions=dict(runs),
        runtime=", ".join(runs),
        executed=sum(bool(f.get("runtime")) for f in features),
    )
    return row


def _failed(name, reason=execution.DIVERGED):
    detail = f"on {DEVICE} as SPIR-V from dxc, the translation {reason}\nword 3"
    return feature_entry(name, "wrong", detail=detail) | {"runtime": DEVICE}


def _open(row):
    state = issues_after(issues.plan(coverage_report(row), []))
    [bug] = [issue for issue in state if issue.key.startswith("wrong/")]
    return state, bug


@pytest.mark.parametrize(
    "language,name,compiler",
    [
        ("wgsl", "workgroupBarrier", "naga"),
        ("wgsl", "storageBarrier", "naga"),
        ("slang", "GroupMemoryBarrierWithGroupSync", "slangc"),
        ("slang", "DeviceMemoryBarrierWithGroupSync", "slangc"),
        ("slang", "AllMemoryBarrierWithGroupSync", "slangc"),
        ("spirv", "OpControlBarrier", ""),
        ("rust", "all_memory_barrier", "rust-gpu"),
        ("rust", "subgroup_barrier", "rust-gpu"),
        ("rust", "control_barrier", "rust-gpu"),
        *[
            (language, f"{scope}MemoryBarrier", compiler)
            for scope in ("Group", "Device", "All")
            for language, compiler in (
                ("hlsl", "dxc"),
                ("hlsl", ""),
                ("slang", "slangc"),
            )
        ],
        *[
            ("hlsl", f"{scope}MemoryBarrierWithGroupSync", compiler)
            for scope in ("Group", "Device", "All")
            for compiler in ("dxc", "")
        ],
    ],
)
def test_a_withheld_barrier_shader_needs_a_real_device_comparison_to_recover(
    language, name, compiler
):
    def source(feature):
        return _row(feature) | {"language": language}

    host, other = (
        (OTHER, DEVICE) if language == "hlsl" and not compiler else (DEVICE, OTHER)
    )
    via = f" as SPIR-V from {compiler}" if compiler else ""
    fence = name.endswith(("MemoryBarrier", "_memory_barrier"))
    reason = execution.LOST_FENCE if fence else execution.LOST_BARRIER
    if language == "rust" and not fence:
        reason = execution.LOST_SUBGROUP
    detail = f"on {host}{via}, the translation {reason}"
    failed = source(feature_entry(name, "wrong", detail=detail))
    assert failed["executed"] == 0
    state, bug = _open(failed)
    if fence or language == "rust":
        assert "withheld before dispatch" in bug.body
        assert (
            "memory ordering before the store"
            if fence
            else "subgroup synchronization before the store"
        ) in bug.body
    else:
        assert "withheld to avoid a data race" in bug.body
    assert f"--runtimes {host}" in bug.body
    passed = feature_entry(name, "supported")
    for row in (failed, source(passed), source(passed | {"runtime": other})):
        assert not any(
            a.number == bug.number or a.kind == "create"
            for a in issues.plan(coverage_report(row), state)
        )
    fixed = source(passed | {"runtime": host})
    closed = issues.plan(coverage_report(fixed), state)
    assert any(a.number == bug.number and a.kind == "close" for a in closed)


@pytest.mark.parametrize(
    "evidence",
    [
        {},
        {"linked": DEVICE},
        {"runtime": OTHER},
        {"runtime_failures": {DEVICE: "timeout"}},
        {"runtime": DEVICE, "runtime_failures": {DEVICE: "runtime-error"}},
        {"runtime": DEVICE, "unrun": [f"on {DEVICE}, its native probe timed out"]},
        {"runtime": DEVICE, "outcome": "untested"},
        {"runtime": DEVICE, "outcome": "refused"},
    ],
)
def test_only_the_recorded_device_can_close_the_bug_and_its_tracking_issue(evidence):
    state, bug = _open(_row(_failed("p")))
    partial = feature_entry("p", "supported") | evidence
    passed = feature_entry("p", "supported") | {"runtime": f"{OTHER}, {DEVICE}"}
    unrelated = feature_entry("q", "supported") | {"runtime": DEVICE}
    report = coverage_report(_row(partial, unrelated), _row(passed, direction="input"))
    changes = issues.plan(report, state)
    assert not any(a.kind == "close" or a.number == bug.number for a in changes)
    closed = issues.plan(coverage_report(_row(passed)), state)
    assert {a.number for a in closed if a.kind == "close"} == {i.number for i in state}


def test_missing_runtime_totals_or_a_dropped_feature_do_not_confirm_a_fix():
    state, _ = _open(_row(_failed("p")))
    passed = feature_entry("p", "supported") | {"runtime": DEVICE}
    for bad in (0, -1, True, 2, "1", None):
        row = _row(passed) | {"executions": {DEVICE: bad}}
        assert not issues.plan(coverage_report(row), state)
        assert not issues.plan(coverage_report(_row(passed) | {"executed": bad}), state)
    other = _row(passed | {"name": "q"})
    assert not issues.plan(coverage_report(other), state)


def test_a_new_compiler_failure_cannot_take_over_an_unverified_device_bug():
    state, bug = _open(_row(_failed("p")))
    failure = feature_entry("p", "wrong", detail="compiler rejected the shader")
    changes = issues.plan(coverage_report(_row(failure)), state)
    assert not any(a.number == bug.number for a in changes)
    assert any(a.kind == "create" and a.key.startswith("wrong/") for a in changes)
    # A different failure on the original device can keep the same issue number.
    row = _row(_failed("p", execution.REJECTED))
    changes = issues.plan(coverage_report(row), state, new_bugs=0)
    assert any(a.number == bug.number and a.kind == "edit" for a in changes)


def test_partial_group_keeps_unmeasured_probes_and_adds_new_ones_without_duplicates():
    state, bug = _open(_row(_failed("p"), _failed("q")))
    unseen = feature_entry("p", "supported") | {"runtime": OTHER}
    partial = coverage_report(_row(unseen, _failed("q"), _failed("r")))
    changes = issues.plan(partial, state)
    [edit] = [a for a in changes if a.key.startswith("wrong/")]
    assert (edit.kind, edit.number, edit.key) == ("edit", bug.number, bug.key)
    assert set(issues._covered(edit.body)) == {"p", "q", "r"}
    assert "Still awaiting the same device check for `p`" in edit.body
    assert "Affected features: `q`, `r`." in edit.body
    updated = issues_after(changes, state)
    assert not issues.plan(partial, updated)
    fixed = [feature_entry(n, "supported") | {"runtime": DEVICE} for n in "qr"]
    assert not issues.plan(coverage_report(_row(unseen, *fixed)), updated)
    complete = _row(unseen | {"runtime": DEVICE}, *fixed)
    assert any(
        a.number == bug.number and a.kind == "close"
        for a in issues.plan(coverage_report(complete), updated)
    )


def test_a_driver_link_error_requires_a_link_on_that_driver():
    driver = "opengles-llvmpipe"
    detail = f"on {driver}, the translation {linking.UNLINKED}\nmissing input"
    failed = feature_entry("p", "wrong", detail=detail) | {"linked": driver}
    state, bug = _open(backend_row("gles", "input", [failed]))
    assert "--execute" in bug.body and "--runtimes" not in bug.body
    passed = feature_entry("p", "supported")
    for adapter in ("", "opengl-llvmpipe", driver):
        row = backend_row("gles", "input", [passed | {"linked": adapter}])
        row.update(linked=int(bool(adapter)), linker=adapter)
        changes = issues.plan(coverage_report(row), state)
        closed = any(a.number == bug.number and a.kind == "close" for a in changes)
        assert closed == (adapter == driver)
    for bad in (0, -1, True, 2, "1", None):
        assert not issues.plan(coverage_report(row | {"linked": bad}), state)


def test_old_webgpu_diagnostics_and_incomplete_device_reports_stay_open():
    state, bug = _open(_row(_failed("p")))
    old = "on webgpu-vulkan, the translation computes different results: lane 2"
    before = _failed("p")["detail"]
    for diagnostic in (old, "diagnostic missing"):
        body = bug.body.replace(before, diagnostic)
        if diagnostic == old:
            body = body.replace(" --execute", "")
        legacy = replace(bug, body=body.replace("\n", "\r\n"))
        partial = _row(feature_entry("p", "supported") | {"runtime": DEVICE})
        assert not issues.plan(coverage_report(partial), [legacy])


def test_an_inconsistent_per_device_counter_cannot_retire_an_issue():
    state, _ = _open(_row(_failed("p")))
    passed = feature_entry("p", "supported") | {"runtime": DEVICE}
    other = feature_entry("q", "supported") | {"runtime": OTHER}
    row = _row(passed, other)
    assert (
        issues.plan(coverage_report(row | {"executions": {DEVICE: 2, OTHER: 1}}), state)
        == []
    )
    assert issues.plan(coverage_report(row | {"runtime": OTHER}), state) == []
    assert issues.plan(coverage_report(row | {"runtime": None}), state) == []
    assert (
        issues.plan(
            coverage_report(row | {"features": [passed, other | {"runtime": None}]}),
            state,
        )
        == []
    )
    assert {a.kind for a in issues.plan(coverage_report(row), state)} == {"close"}


def test_partial_compiler_runs_also_retain_unmeasured_group_members():
    def wrong(name):
        return feature_entry(name, "wrong", detail="bad declaration")

    state, bug = _open(_row(wrong("sin"), wrong("cos")))
    partial = coverage_report(_row(wrong("sin"), feature_entry("cos", "untested")))
    changes = issues.plan(partial, state)
    [edit] = [a for a in changes if a.number == bug.number]
    assert set(issues._covered(edit.body)) == {"sin", "cos"}
    assert "Still awaiting a compiler verdict for `cos`." in edit.body
    assert not issues.plan(partial, issues_after(changes, state))


@pytest.mark.parametrize(
    "reason,failure",
    [
        ("lane 1 expected 1, got 0", execution.DIVERGED),
        ("invalid WebGPU translation: pipeline rejected", execution.REJECTED),
    ],
)
def test_legacy_webgpu_reports_reproduce_the_original_device_check(reason, failure):
    device = "webgpu-vulkan"
    detail = f"on {device}, the translation computes different results: {reason}"
    assert execution.failure(detail) == failure
    assert not execution.found(f"on {device}, no Vulkan adapter")
    feature = feature_entry("subgroupElect", "wrong", detail=detail) | {
        "runtime": device
    }
    failed = _row(feature, direction="input") | {"language": "wgsl"}
    state, bug = _open(failed)
    assert (
        "--feature subgroupElect --execute --keep probes --runtimes webgpu-vulkan"
        in bug.body
    )
    if failure == execution.REJECTED:
        assert "the runtime that runs the native WGSL probe rejects it" in bug.body
    archived = replace(bug, body=bug.body.replace(" --execute", ""))
    state[state.index(bug)] = archived
    for runtime in ("", DEVICE, device):
        good = feature_entry("subgroupElect", "supported") | {"runtime": runtime}
        rerun = _row(good, direction="input") | {"language": "wgsl"}
        changes = issues.plan(coverage_report(rerun), state)
        assert any(a.kind == "close" and a.number == bug.number for a in changes) == (
            runtime == device
        )


def _with_ir(*rows):
    return coverage_report(*rows, ir.build(list(rows)))


def test_ir_summary_waits_for_the_last_unverified_output_member():
    failed = _failed("exchange") | {"semantic": "OpAtomicExchange"}
    state = issues_after(issues.plan(_with_ir(_row(failed)), []))
    assert {i.key for i in state if i.key.startswith("tracking/")} == {
        "tracking/hlsl/output",
        "tracking/crossgl/ir",
    }
    missing = feature_entry("exchange", "supported") | {"semantic": "OpAtomicExchange"}
    for fields in (
        {},
        {"runtime": OTHER},
        {"unrun": [f"on {DEVICE}, its native probe diverged from the expected output"]},
    ):
        held = issues.plan(_with_ir(_row(missing | fields)), state)
        assert not held
    unrelated = feature_entry("other", "supported") | {"runtime": DEVICE}
    assert not issues.plan(_with_ir(_row(unrelated)), state)
    good = _row(missing | {"runtime": DEVICE})
    closed = issues.plan(_with_ir(good), state)
    assert {a.number for a in closed if a.kind == "close"} == {i.number for i in state}


@pytest.mark.parametrize("alternative", ["other backend", "same backend", "SPIR-V"])
def test_ir_can_recover_through_another_proven_member(alternative):
    failed = _failed("exchange") | {"semantic": "OpAtomicExchange"}
    state = issues_after(issues.plan(_with_ir(_row(failed)), []))
    missing = feature_entry("exchange", "supported") | {"semantic": "OpAtomicExchange"}
    accepted = feature_entry("swap", "supported") | {"semantic": "OpAtomicExchange"}
    if alternative == "SPIR-V":
        recovery = _with_ir(
            _row(missing | {"outcome": "refused", "expressed": "spirv"})
        )
    elif alternative == "same backend":
        recovery = _with_ir(_row(missing, accepted))
    else:
        recovery = _with_ir(_row(missing), backend_row("wgsl", "output", [accepted]))
    closed = [
        action.key for action in issues.plan(recovery, state) if action.kind == "close"
    ]
    assert closed == ["tracking/crossgl/ir"]


def test_other_ir_gaps_are_still_visible_when_a_device_check_is_pending():
    failed = _failed("exchange") | {"semantic": "OpAtomicExchange"}
    state = issues_after(issues.plan(_with_ir(_row(failed)), []))
    unmeasured = feature_entry("exchange", "supported") | {
        "semantic": "OpAtomicExchange"
    }
    refusal = feature_entry("other", "refused", detail="unsupported")
    changes = issues.plan(_with_ir(_row(unmeasured, refusal)), state)
    [summary] = [change for change in changes if change.key == "tracking/crossgl/ir"]
    assert summary.kind == "edit" and "other" in summary.body
