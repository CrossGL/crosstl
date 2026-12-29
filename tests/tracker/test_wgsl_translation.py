"""A direct WGSL translation check leaves the failed SPIR-V route visible."""

from dataclasses import replace

from tools.coverage import execution, report, validators
from tools.coverage.model import PAIR, Feature, Result
from tools.tracker import engine
from tools.tracker.model import items_of
from tools.tracker.sources import coverage


def test_only_a_matching_readback_can_retire_a_wgsl_translation_failure(monkeypatch):
    monkeypatch.setattr(validators, "version", lambda name: name)
    feature = Feature("glsl", "compute", "specialization-array-size", None)
    mixed = "vulkan-lavapipe-to-webgpu-vulkan"
    invalid = Result(
        feature,
        PAIR,
        "supported",
        into="wgsl",
        unrun="on vulkan-lavapipe, the translation did not run (invalid)\n"
        "error: line 35: [VUID-StandaloneSpirv-None-10684] Workgroup ArrayStride",
    )
    good = replace(invalid, runtime=mixed)
    wrong = replace(
        good,
        outcome="wrong",
        detail=f"on {mixed}, the translation {execution.DIVERGED}\n64 output words differ.",
    )

    def plan(result, previous):
        data = report.build([result], [], [], True, cells=[("glsl", "wgsl")])
        data["matrix"] = {"commit": data["commit"], "date": data["date"]}
        scans = coverage.scan(data, "o/r", published=True)
        actions, deferred = engine.plan(scans, previous)
        assert not deferred
        return actions

    (checker,) = plan(invalid, [])
    assert checker.key == "pair-check/wgsl/runtime/vulkan-lavapipe"
    old = engine.applied([], [(checker, 1, 1)])
    assert not plan(good, old)
    summary, issue = plan(wrong, old)
    assert summary.key == "matrix/wgsl" and issue.key.startswith("matrix/wgsl/")
    assert items_of(issue.body) == {f"runtime/{mixed}/glsl/wgsl/{feature.name}"}
    assert f"--runtimes {mixed} --execute" in issue.body
    old = engine.applied(old, [(summary, 2, 2), (issue, 3, 3)])
    assert not plan(wrong, old)
    assert not plan(invalid, old)
    assert {(a.kind, a.key) for a in plan(good, old)} == {
        ("close", summary.key),
        ("close", issue.key),
    }
