"""Dispatch boundaries and evidence for the direct WGSL fragment sampler checks."""

import json
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.coverage.issue_cases import issues_after
from tools.coverage import execution, issues, report, tint, validators, wgsl_samples
from tools.coverage.model import PAIR, Feature, Result
from tools.tracker import engine
from tools.tracker.sources import coverage

DEVICE = "webgpu-vulkan"
SAMPLE = wgsl_samples.PROBES["textureSample"]
ROW = Result(SAMPLE, "input", "supported", sources=("native", "translation"))


def _image():
    # Each texel at mip level two covers one pixel. The second draw
    # changes the sign of all channels. The cleared border never changes.
    words = []
    for sign in (1, -1):
        for y in range(6):
            for x in range(6):
                color = (-13, -7, -11, -9)
                if 1 <= x <= 4 and 1 <= y <= 4:
                    first = 16 * (y - 1) + 4 * (x - 1)
                    color = [sign * (2 + i / 512) for i in range(first, first + 4)]
                words.extend(struct.unpack("<4I", struct.pack("<4f", *color)))
    return words


def _read(monkeypatch, data):
    def draw(payload, *, script):
        assert script == "samples.mjs"
        assert payload == ("native", "translation", False, False)
        return SimpleNamespace(returncode=0, stdout=json.dumps(data)), ""

    monkeypatch.setattr(tint, "_run", draw)
    (row,), _ = execution.run([ROW], runtimes=DEVICE)
    return row


def test_only_the_exact_fragment_overloads_use_dawn():
    for feature in wgsl_samples.PROBES.values():
        assert execution.executable(replace(ROW, feature=feature))
    for feature in (
        replace(SAMPLE, category="compute"),
        replace(SAMPLE, signature=None),
        replace(SAMPLE, counterpart=None),
        replace(SAMPLE, stage="vertex"),
        replace(SAMPLE, name="textureSampleLevel"),
        replace(SAMPLE, target="vulkan"),
    ):
        assert not execution.executable(replace(ROW, feature=feature))
    for row in (
        replace(ROW, reference="wgsl"),
        replace(ROW, direction=PAIR, into="hlsl"),
        replace(ROW, partner_target="other"),
        replace(ROW, sources=()),
        replace(ROW, outcome="wrong"),
    ):
        assert not execution.executable(row)


def test_rendering_and_dispatch_require_separate_evidence(monkeypatch):
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(tint, "_run", lambda *a, **kw: (None, "no Vulkan adapter"))
    stale = replace(ROW, runtime=DEVICE)
    (missing,), used = execution.run([stale], runtimes="available")
    assert not used and not missing.runtime and "no Vulkan adapter" in missing.unrun
    assert execution.idle([missing]) == ["wgsl"]
    (elsewhere,), used = execution.run([stale], runtimes="vulkan-lavapipe")
    assert not used and not elsewhere.runtime
    assert elsewhere.unrun == wgsl_samples.NOT_SELECTED
    assert not execution.idle([elsewhere], runtimes="vulkan-lavapipe")

    compute = Result(
        Feature("wgsl", "compute", "shared-memory", None),
        "input",
        "supported",
        sources=("fin[i]", "fin[i]"),
        runtime=DEVICE,
    )
    assert execution.idle([compute, missing]) == ["wgsl"]
    assert execution.idle([replace(compute, runtime=""), stale]) == ["wgsl"]
    assert not execution.idle([compute, stale])
    assert execution.idle([replace(stale, runtime="vulkan-lavapipe")]) == ["wgsl"]


def test_partial_or_malformed_draws_give_no_verdict(monkeypatch):
    good = _image()
    for bad in (
        None,
        [],
        good[:-1],
        good + [0],
        [True] + good[1:],
        good[:-1] + [2**32],
        {"rejected": ""},
        {"rejected": "fault", "code": 1},
    ):
        for images in ([good, bad], [bad, good]):
            result = _read(monkeypatch, images)
            assert result.outcome == "supported" and not result.runtime
            assert "invalid WebGPU texture readback" in result.unrun


@pytest.mark.parametrize("failed", [None, 1, 2])
def test_only_an_explicit_reference_failure_reports_the_native_draw(
    monkeypatch, failed
):
    reason = "invalid WebGPU reference: missing binding"
    process = None if failed is None else SimpleNamespace(returncode=failed)
    monkeypatch.setattr(tint, "_run", lambda *a, **kw: (process, reason))
    (row,), used = execution.run([ROW], runtimes=DEVICE)
    assert not used and not row.runtime and row.outcome == "supported"
    assert ("its native probe did not run (invalid)" in row.unrun) == (failed == 2)


@pytest.mark.parametrize("index", [0, 28, 115, 144, 257, 287])
def test_every_channel_and_both_borders_are_checked(monkeypatch, index):
    good = _image()
    bad = good.copy()
    bad[index] ^= 1
    wrong = _read(monkeypatch, [good, bad])
    assert wrong.runtime == DEVICE and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert f"channel {index % 4}" in wrong.detail
    for translated in (good, bad, {"rejected": "wrong binding"}):
        failed = _read(monkeypatch, [bad, translated])
        assert not failed.runtime and "its native probe diverged" in failed.unrun


def test_sampler_failures_reconcile_against_measured_readbacks_only(monkeypatch):
    monkeypatch.setattr(validators, "version", lambda name: name)
    good = _image()
    changed = good.copy()
    changed[28] ^= 1

    def submitted(images):
        return report.build([_read(monkeypatch, images)], ["wgsl"], ["input"], True)

    valid = submitted([good, good])
    broken = submitted([changed, changed])
    partial = submitted([good, good[:-1]])
    wrong = submitted([good, changed])

    def probes(data, old):
        scans = coverage.scan(data, "o/r", published=True)
        actions, deferred = engine.plan(scans, old)
        assert not deferred
        return actions

    (checker,) = probes(broken, [])
    assert checker.key == f"probe/wgsl/runtime/{DEVICE}"
    assert not issues.plan(broken, []) and not probes(wrong, [])
    previous = engine.applied([], [(checker, 1, 1)])
    assert not probes(broken, previous) and not probes(partial, previous)
    (recovered,) = probes(valid, previous)
    assert recovered.kind == "close" and recovered.key == checker.key
    actions = issues.plan(wrong, [])
    (defect,) = (a for a in actions if a.key.startswith("wrong/wgsl/input/"))
    assert "--feature textureSample" in defect.body
    assert f"--runtimes {DEVICE}" in defect.body
    previous = issues_after(actions)
    for data in (wrong, broken, partial):
        assert not [a for a in issues.plan(data, previous) if a.key == defect.key]
    (fixed,) = (a for a in issues.plan(valid, previous) if a.key == defect.key)
    assert fixed.kind == "close"
