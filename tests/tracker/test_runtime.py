"""Native execution failures in compiler-supported coverage rows and matrix cells."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_from_opencl,
    opencl_compute,
    opencl_from_gles,
    report,
)
from tools.coverage.model import PAIR, Feature, Result
from tools.tracker import engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage, runtime

COMMIT = "a" * 40
DEVICE = "vulkan-lavapipe"


@pytest.fixture(autouse=True)
def current(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", COMMIT)


def failed(name, outcome="timeout", *, native="preserved", worker=True, device=DEVICE):
    feature = Feature("glsl", "function", name, None)
    result = Result(feature, PAIR, "supported", into="spirv")
    source = {
        "runtime": DEVICE,
        "outcome": native,
        "execution": {"status": "executed"},
    }
    target = {"runtime": device, "outcome": outcome}
    if worker:
        target["execution"] = {"status": outcome, "message": "dispatch failed"}
    judged = execution._judge(
        result, source, target, {}, False, "", True, None, None, 0
    )
    return replace(judged, unrun=f"on {DEVICE}, {judged.unrun}")


def succeeded(name, device=DEVICE):
    return replace(failed(name), runtime=device, unrun="", runtime_failures={})


def matrix(*results):
    data = {
        "commit": COMMIT,
        "backends": [],
        "pairs": report._pairs(list(results), [("glsl", "spirv")], True),
    }
    return report.loads(report.dumps(data))


def test_execution_faults_survive_the_report_without_changing_compiler_scores():
    data = matrix(failed("sin"), failed("cos", "runtime-error"))
    (pair,) = data["pairs"]
    assert pair["score"] == 100 and pair["executed"] == 0
    assert pair["features"][0]["runtime_failures"] == {DEVICE: "runtime-error"}
    scans = coverage.scan(data, "o/r")
    (finding,) = (finding for scan in scans for finding in scan.findings)
    assert finding.key == f"runtime/pair/glsl/spirv/{DEVICE}"
    assert items_of(finding.body) == {"function/sin", "function/cos"}
    assert (
        f"--backend spirv --pairs published/coverage.json --runtimes {DEVICE} --feature cos"
        in finding.body
    )
    assert "`features/`" in finding.body and "`features/pairs/`" in finding.body
    assert "--execute --keep probes --output replay.json" in finding.body
    assert COMMIT in finding.body and "dispatch failed" in finding.body
    assert "timeout" in finding.body and "runtime-error" in finding.body
    assert "priority:high" in finding.labels


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": "harness-error"},
        {"outcome": "worker-error"},
        {"outcome": "unavailable"},
        {"outcome": "refused"},
        {"native": "driver-rejected"},
        {"native": "timeout"},
        {"device": "other-device"},
        {"worker": False},  # A timeout before execution, such as during validation.
    ],
)
def test_only_an_execution_failure_after_a_native_success_counts(changes):
    result = failed("sin", **changes)
    assert result.unrun and not result.runtime_failures
    assert not runtime.scan(matrix(result), "o/r")


def test_only_the_matching_feature_and_runtime_can_resolve_a_fault():
    scan = runtime.scan(matrix(failed("sin"), failed("cos")), "o/r")
    (create,) = engine.plan(scan, [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    for other in (
        matrix(succeeded("cos"), succeeded("sin", "other-device")),
        matrix(succeeded("cos"), failed("sin", native="timeout")),
        matrix(succeeded("cos"), replace(failed("sin"), outcome="refused")),
        matrix(succeeded("cos")),
    ):
        assert engine.plan(runtime.scan(other, "o/r"), issues) == ([], 0)
    partial = runtime.scan(matrix(succeeded("sin"), failed("tan")), "o/r")
    (update,) = engine.plan(partial, issues)[0]
    assert update.kind == "edit"
    assert items_of(update.body) == {"function/cos", "function/tan"}
    clean = runtime.scan(matrix(succeeded("sin"), succeeded("cos")), "o/r")
    (close,) = engine.plan(clean, issues)[0]
    assert close.kind == "close"


@pytest.mark.parametrize(
    ("source", "target", "name", "compilers"),
    [
        ("gles", "hlsl", "bitCount", "glslangValidator and dxc"),
        ("slang", "gles", "firstbithigh", "slangc and glslangValidator"),
    ],
)
def test_es_pair_mismatches_need_the_same_vulkan_comparison_to_close(
    source, target, name, compilers
):
    def scan(result, *, counted=True):
        pairs = report._pairs([result], [(source, target)], True)
        if not counted:
            pairs[0].pop("executions")
        data = {"commit": COMMIT, "backends": [], "pairs": pairs}
        return [coverage.matrix(data, "o/r")]

    feature = Feature(source, "function", name, None)
    good = Result(feature, PAIR, "supported", into=target, runtime=DEVICE)
    bad = replace(
        good,
        outcome="wrong",
        detail=f"on {DEVICE} as SPIR-V from {compilers}, the translation {execution.DIVERGED}",
    )
    actions, waiting = engine.plan(scan(bad), [])
    summary, defect = actions
    assert not waiting and summary.key == f"matrix/{target}"
    assert defect.key.startswith(f"matrix/{target}/")
    assert f"--runtimes {DEVICE}" in defect.body
    for action in actions:
        assert items_of(action.body) == {f"runtime/{DEVICE}/{source}/{target}/{name}"}
    issues = engine.applied([], [(summary, 1, 1), (defect, 2, 2)])
    for unverified in (
        scan(bad),
        scan(good, counted=False),
        scan(replace(good, runtime="")),
        scan(replace(good, runtime="opengles-llvmpipe")),
    ):
        assert engine.plan(unverified, issues) == ([], 0)
    closed, waiting = engine.plan(scan(good), issues)
    assert not waiting and [a.kind for a in closed] == ["close", "close"]


def test_each_runtime_and_measurement_keeps_its_own_evidence():
    data = matrix(failed("sin"))
    row = {
        "language": "glsl",
        "direction": "output",
        "executes": True,
        "features": [report._verdict(succeeded("sin", "opengl-llvmpipe"))],
    }
    merged = report._with_executions(row, data["pairs"][0])
    assert merged["executions"] == {"opengl-llvmpipe": 1}
    data["backends"] = [merged]
    data["matrix"] = {"commit": "b" * 40}
    scans = runtime.scan(data, "o/r")
    (finding,) = (finding for scan in scans for finding in scan.findings)
    assert finding.key == f"runtime/row/glsl/output/{DEVICE}"
    assert "--direction output --runtimes vulkan-lavapipe" in finding.body
    assert "published/" not in finding.body and "--pairs" not in finding.body
    data["commit"] = "c" * 40
    assert not runtime.scan(data, "o/r")
    data["matrix"] = {"commit": COMMIT}
    (fresh,) = runtime.scan(data, "o/r")
    assert fresh.findings[0].key == f"runtime/pair/glsl/spirv/{DEVICE}"


def test_free_text_and_conflicting_measurements_cannot_open_or_close_issues():
    data = matrix(failed("sin"))
    (feature,) = data["pairs"][0]["features"]
    assert "timeout" in feature["unrun"][0]
    del feature["runtime_failures"]
    assert not runtime.scan(data, "o/r")
    feature["runtime_failures"] = {DEVICE: "timeout"}
    feature["runtime"] = DEVICE
    data["pairs"][0].update(executed=1, executions={DEVICE: 1})
    assert not runtime.scan(data, "o/r")


@pytest.mark.parametrize("status", ["timeout", "runtime-error"])
def test_a_native_failure_and_a_translation_status_cannot_agree(status):
    result = failed("sin", status)
    data = matrix(result)
    (create,) = engine.plan(runtime.scan(data, "o/r"), [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    target = result.unrun
    native = failed("sin", native="timeout").unrun
    other = "runtime-error" if status == "timeout" else "timeout"
    feature = data["pairs"][0]["features"][0]
    feature["validation_timeout"] = "spirv-val"
    assert not runtime.scan(data, "o/r")
    del feature["validation_timeout"]
    for reasons in (
        [native],
        [target, native],
        [native, target],
        [failed("sin", other).unrun],
        [f"on {DEVICE}, {other}"],
        [f"on {DEVICE}, its native probe diverged from the expected output"],
        [f"on {DEVICE}, missing compiler"],
        [target, None],
        target,
    ):
        feature["unrun"] = reasons
        assert not runtime.scan(data, "o/r"), reasons
        assert engine.plan(coverage.scan(data, "o/r"), issues) == ([], 0)
        assert engine.plan(coverage.scan(data, "o/r"), []) == ([], 0)

    # The other device's failure and quoted driver logs do not contradict
    # the matching status. An older typed record can omit the log entirely.
    for reasons in (
        [],
        [target, target],
        [native.replace(DEVICE, "d3d12-warp"), target],
        [target + "\n" + native],
    ):
        feature["unrun"] = reasons
        (scan,) = runtime.scan(data, "o/r")
        assert scan.findings[0].key == create.key
        assert items_of(scan.findings[0].body) == {"function/sin"}


def test_one_conflicting_device_does_not_erase_a_second_failure_or_prove_recovery():
    data = matrix(failed("floor"), failed("sin"))
    (create,) = engine.plan(runtime.scan(data, "o/r"), [])[0]
    issues = engine.applied([], [(create, 1, 1)])
    feature = data["pairs"][0]["features"][0]
    assert feature["name"] == "floor"
    other = "d3d12-warp"
    feature["runtime_failures"][other] = "runtime-error"
    feature["unrun"] = [
        failed("floor", native="driver-rejected").unrun,
        f"on {other}, the translation did not run (runtime-error)\nDispatch error",
    ]
    scans = runtime.scan(data, "o/r")
    assert {scan.findings[0].key: scan.observed for scan in scans} == {
        create.key: {"function/sin"},
        f"runtime/pair/glsl/spirv/{other}": {"function/floor"},
    }
    actions, deferred = engine.plan(scans, issues)
    assert not deferred and len(actions) == 2
    by_key = {action.key: action for action in actions}
    edit, new = by_key[create.key], by_key[f"runtime/pair/glsl/spirv/{other}"]
    assert edit.kind == "edit" and edit.key == create.key
    assert items_of(edit.body) == {"function/floor", "function/sin"}
    assert "earlier failures still need a result" in edit.body
    assert new.kind == "create" and new.key.endswith(other)
    assert "Dispatch error" in new.body and "driver-rejected" not in new.body
    issues = engine.applied(issues, [(edit, 1, 1), (new, 2, 2)])
    assert engine.plan(scans, issues) == ([], 0)
    good = matrix(succeeded("floor"), succeeded("sin"))
    (closed,) = engine.plan(runtime.scan(good, "o/r"), issues)[0]
    assert closed.kind == "close" and closed.key == create.key


@pytest.mark.parametrize("source", ["gles", "opencl"])
def test_pocl_dispatch_failures_can_have_a_driver_message_instead_of_a_status(source):
    feature = Feature(source, "function", "sin", None)

    def scans(failure):
        if source == "gles":
            data = matrix(failure)
        else:
            row = {
                "language": "opencl",
                "direction": "output",
                "executes": True,
                "executed": 0,
                "features": [report._verdict(failure)],
            }
            data = {"commit": COMMIT, "backends": [row]}
        return runtime.scan(data, "o/r")

    for verdict in (
        {"failure": "timeout"},
        {"failure": "runtime-error"},
        {"failure": "runtime-error", "unrun": "clEnqueueNDRangeKernel failed"},
    ):
        if source == "gles":
            route = "pair/gles/opencl"
            row = Result(feature, PAIR, "supported", into="opencl")
            failure = gles_from_opencl.judge(row, {}, verdict, opencl_from_gles.DEVICES)
        else:
            route = "row/opencl/output"
            row = Result(feature, "output", "supported")
            failure = opencl_compute._judge(row, verdict)
        (device,) = failure.runtime_failures
        (scan,) = scans(failure)
        assert scan.findings[0].key == f"runtime/{route}/{device}"
        assert verdict["failure"] in scan.findings[0].body
        for reason in (
            "native probe failed",
            "its native probe changed an input",
            "cannot verify a single PoCL subgroup with consecutive lane IDs",
            "no PoCL CPU device with a compiler",
            "unverified OpenCL kernel arguments or storage indexing",
            "timeout",
        ):
            if reason == verdict["failure"]:
                continue
            conflict = replace(failure, unrun=f"on {device}, {reason}")
            assert not scans(conflict)


@pytest.mark.parametrize("count", [None, True, 0, -1, 2, "1"])
def test_missing_or_contradictory_execution_counts_cannot_close_an_issue(count):
    data = matrix(succeeded("floor"))
    data["pairs"][0]["executions"] = {DEVICE: count}
    assert not runtime.scan(data, "o/r")
