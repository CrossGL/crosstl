"""Check both byte-address launches independently, including the native result."""

import json
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import runner
from tools.coverage import execution, lowering, probes
from tools.coverage import runner as coverage_runner
from tools.coverage import validators
from tools.coverage.model import PAIR, Result
from tools.coverage.storage_probes import BYTE_LOADS, alternate_byte_load, buffer_probe

from .test_execution_rounding import module

HOST = "vulkan-lavapipe"


@pytest.mark.parametrize("feature", BYTE_LOADS, ids=lambda f: f.name)
@pytest.mark.parametrize("direction", ["input", "output"])
def test_both_loads_use_distinct_words_and_aligned_addresses(feature, direction):
    row = Result(feature, direction, "supported")
    first = buffer_probe(row)
    second = alternate_byte_load(row, HOST)
    assert buffer_probe(row, via_spirv=False) == first
    assert first.slots(False) == second.slots(False)
    assert first.slots(True) == second.slots(True)
    width = int(feature.name.split(".Load")[1] or "1")
    assert first.out_count == second.out_count == width
    assert first.threads == second.threads == 1
    (old,), original = first.inputs()
    (new,), data = second.inputs()
    assert (old, new) == (4, 24)
    assert new + width < len(data) and data.dtype == np.uint32
    assert len(set(data)) == len(data) and not set(data).intersection(original)
    expected = np.array([0xFE000001, 0xFE000000, 0x80000001, 0xFFFFFFFF], np.uint32)[
        :width
    ]
    np.testing.assert_array_equal(data[new // 4 : new // 4 + width], expected)
    assert second.check_native(expected)[0]
    assert not second.check_native(first.expected)[0]
    assert not first.check_native(expected)[0]
    for word in range(width):
        damaged = expected.copy()
        damaged[word] ^= 1
        assert not second.check_native(damaged)[0]
    # Constant address, mask, stuck bit, and treating bytes as whole words.
    for alias in (old, new & 15, new | 4, new * 4):
        index = alias // 4
        assert not second.check_native(data[index : index + width])[0]


def test_only_direct_hlsl_byte_loads_on_lavapipe_have_a_second_launch():
    row = Result(BYTE_LOADS[0], "input", "supported")
    for changed in (
        replace(row, direction=PAIR, into="wgsl"),
        replace(row, into="wgsl"),
        replace(row, reference="hlsl"),
        replace(row, storage_offset=3),
        replace(row, storage_format="rgba32f"),
        replace(row, partner_target="wgsl"),
        replace(row, feature=replace(row.feature, stage="fragment")),
        replace(row, feature=replace(row.feature, signature=None)),
        replace(row, feature=replace(row.feature, group="Buffer")),
        replace(
            row, feature=replace(row.feature, name="ByteAddressBuffer.GetDimensions")
        ),
    ):
        assert alternate_byte_load(changed, HOST) is None
    assert alternate_byte_load(row, "d3d12-warp") is None


@pytest.mark.parametrize(
    "fault",
    [
        "",
        "original",
        "second",
        "source",
        "both",
        "guard",
        "missing",
        "duplicate",
        "wrong-input",
        "missing-buffer",
        "other-source",
        "other-module",
        "other-device",
        "target-device",
        "short",
        "driver-rejected",
    ],
)
def test_each_launch_requires_its_own_evidence(monkeypatch, tmp_path, fault):
    feature = BYTE_LOADS[-1]
    shader = probes.build(feature, "hlsl").source
    row = Result(feature, "input", "supported", sources=(shader, shader))
    text = 'OpEntryPoint GLCompute %main "main"\n' + module("%uint")
    monkeypatch.setattr(execution, "as_spirv", lambda *a, **k: text)
    monkeypatch.setattr(execution, "rebinding", lambda *a, **k: "")
    submitted = []

    def simulate(cases, *args, **kwargs):
        records = []
        for case in cases:
            (offset,), data = case.input_buffers
            later = offset == 24
            target = case.id.endswith("-translated")
            submitted.append((case.src, case.slots, offset))
            index = offset // 4
            words = data[index : index + 4].copy()
            if (target and fault == ("second" if later else "original")) or (
                later and (fault == "both" or (not target and fault == "source"))
            ):
                words[-1] ^= 1
            if target and later and fault == "short":
                words = words[:-1]
            match, comparison = case.check(case.inputs, words)
            assembly = runner.digest(case.src.read_bytes())
            hashes = [runner.digest(x.tobytes()) for x in case.input_buffers]
            if target and later:
                if fault == "missing":
                    continue
                if fault == "wrong-input":
                    hashes[0] = runner.digest(np.array([4], np.uint32).tobytes())
                if fault == "missing-buffer":
                    hashes.pop()
            record = dict(
                case=case.id,
                runtime=HOST,
                outcome="preserved" if match else "diverged",
                numericalMatch=match,
                comparison=comparison,
                inputUnchanged=True,
                outputGuardIntact=True,
                execution=dict(status="executed", runtime=HOST, device="same"),
                sourceSHA256=assembly,
                artifactSHA256=assembly,
                inputSHA256=runner.digest(json.dumps(hashes).encode()),
            )
            if target and later:
                if fault == "other-source":
                    record["sourceSHA256"] = "0" * 64
                if fault == "other-module":
                    record["artifactSHA256"] = "0" * 64
                if fault == "duplicate":
                    records.append(record)
                if fault == "guard":
                    record["outputGuardIntact"] = False
                if fault == "other-device":
                    record["execution"]["device"] = "other"
                if fault == "driver-rejected":
                    record["outcome"] = fault
            if target and fault == "target-device":
                record["execution"]["device"] = "other"
            records.append(record)
        return records

    monkeypatch.setattr(runner, "run_suite", simulate)
    selected = {"spirv": [(SimpleNamespace(id=HOST), None)]}
    results, skipped = execution._execute("hlsl", [(0, row)], selected, tmp_path, True)
    assert not skipped and len(submitted) == 4
    for first, second in zip(submitted[::2], submitted[1::2]):
        assert first[:2] == second[:2]
        assert (first[2], second[2]) == (4, 24)
    *fields, floating = results[0]
    actual = execution._judge(row, *fields, 0, floating=floating)
    if fault in ("original", "second", "driver-rejected"):
        assert (actual.outcome, actual.runtime) == ("wrong", HOST)
        if fault != "driver-rejected":
            assert f"word {7 if fault == 'second' else 3}," in actual.detail
            assert "byte 24" in actual.detail
    elif fault:
        assert actual.unrun and not actual.runtime and actual.outcome == "supported"
        if fault in ("source", "both"):
            assert "its native probe diverged" in actual.unrun
            assert "byte 24" in actual.unrun
    else:
        assert (actual.outcome, actual.runtime) == ("supported", HOST)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native conformance runtimes",
)
def test_hlsl_byte_loads_follow_the_supplied_address_on_lavapipe():
    from tests.conformance.runtimes import provision

    if not lowering.can_lower("hlsl") or not all(
        validators.command(tool) for tool in ("spirv-as", "spirv-val")
    ):
        pytest.skip("needs DXC and SPIR-V Tools")
    runtime = provision(HOST)
    if not runtime.available:
        pytest.skip(runtime.reason)
    jobs = []
    for feature in BYTE_LOADS:
        width = int(feature.name.split(".Load")[1] or "1")
        # Alternate directions for each width and receiver.
        generate = (
            coverage_runner.run_input
            if (width % 2 == 1) == (feature.group == "ByteAddressBuffer")
            else coverage_runner.run_output
        )
        row = generate(feature, "hlsl")
        assert row.outcome == "supported" and len(row.sources) == 2
        native, target = row.sources
        mask = target.replace("(a0)", "(a0 & 15u)")
        stuck = native.replace("(a0)", "(a0 | 4u)")
        constant = target.replace("(a0)", "(4u)")
        same_fault = target.replace("(a0)", "(a0 | 4u)")
        assert len({target, mask, same_fault, constant}) == 4 and native != stuck
        jobs.extend(
            [
                row,
                replace(row, sources=(native, mask)),
                replace(row, sources=(native, constant)),
                replace(row, sources=(stuck, same_fault)),
                replace(row, sources=(stuck, mask)),
            ]
        )
    results, used = execution.run(jobs, runtimes=HOST, workers=1)
    assert used == [HOST] and len(results) == 40
    for start in range(0, len(results), 5):
        same, masked, fixed, shared, crossed = results[start : start + 5]
        assert (same.outcome, same.runtime) == ("supported", HOST), same
        width = int(same.feature.name.split(".Load")[1] or "1")
        for wrong in (masked, fixed):
            assert (wrong.outcome, wrong.runtime) == ("wrong", HOST), wrong
            assert f"{width} output words differ" in wrong.detail
            assert f"word {width}," in wrong.detail and "byte 24" in wrong.detail
        for withheld in (shared, crossed):
            assert withheld.outcome == "supported" and not withheld.runtime
            assert (
                "its native probe diverged" in withheld.unrun
                and "byte 24" in withheld.unrun
            )
