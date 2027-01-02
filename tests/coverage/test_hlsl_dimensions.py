"""Verify buffer size queries against the actual upload before comparing the translation."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, features, lowering, pairs, runner, validators
from tools.coverage.model import PAIR, Result
from tools.coverage.storage_probes import (
    DIMENSION_QUERIES,
    WGSL_DIMENSIONS,
    alternate_read,
    buffer_probe,
    dimension_reference,
)

HOST = "vulkan-lavapipe"


def _routes():
    for feature in DIMENSION_QUERIES:
        for direction in ("input", "output"):
            yield feature, direction
        if feature.name in WGSL_DIMENSIONS:
            yield feature, PAIR


@pytest.mark.parametrize(
    "feature,direction", list(_routes()), ids=lambda x: getattr(x, "name", x)
)
def test_sizes_come_from_the_uploaded_buffers(feature, direction):
    row = Result(
        feature,
        direction,
        "supported",
        into="wgsl" if direction == PAIR else "",
        sources=("original", "translated"),
    )
    first = buffer_probe(row)
    second = alternate_read(row, HOST)
    assert first.slots(False) == second.slots(False)
    assert first.slots(True) == second.slots(True)
    assert first.threads == second.threads == 1
    for probe, dummy_size, count in ((first, 3, 7), (second, 5, 13)):
        dummy, data = probe.inputs()
        assert dummy.nbytes == dummy_size * 4 and data.nbytes == count * 4
        assert data.dtype == dummy.dtype == np.float32
        assert data.tolist() == list(range(7) if probe is first else range(1, 14))
        expected = [count * 4] if "ByteAddress" in feature.name else [count, 4]
        words, name, active, rule = dimension_reference(row, (dummy, data), "module")
        assert words.dtype == np.uint32 and words.tolist() == expected
        assert active == probe.out_count == len(expected) and name == feature.name
        assert probe.check_native(words)[0]
        for index in range(active):
            changed = words.copy()
            changed[index] ^= 1
            assert not probe.check_native(changed)[0]
        for different, payload, assembly in (
            (replace(row, sources=("other", "translated")), (dummy, data), "module"),
            (row, (dummy, data), "other"),
            (row, (dummy + 1, data), "module"),
            (row, (dummy, data + 1), "module"),
        ):
            assert dimension_reference(different, payload, assembly)[-1] != rule
        smaller = dimension_reference(row, (dummy, data[:-1]), "module")[0]
        assert smaller[0] == expected[0] - (4 if active == 1 else 1)
        assert not probe.check_native(smaller)[0]


def test_only_the_verified_size_query_profiles_repeat():
    for feature in DIMENSION_QUERIES:
        row = Result(feature, "input", "supported")
        assert alternate_read(row, "d3d12-warp") is None
        for other in (
            replace(row, into="wgsl"),
            replace(row, direction=PAIR, into="rust"),
            replace(row, reference="hlsl"),
            replace(row, storage_offset=1),
            replace(row, storage_format="rgba32f"),
            replace(row, partner_target="wgsl"),
            replace(row, feature=replace(feature, signature=None)),
            replace(row, feature=replace(feature, group="Texture2D")),
            replace(row, feature=replace(feature, stage="fragment")),
        ):
            assert alternate_read(other, HOST) is None
        pair = replace(row, direction=PAIR, into="wgsl")
        assert bool(alternate_read(pair, HOST)) == ("ByteAddress" not in feature.name)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native conformance runtimes",
)
def test_hlsl_buffer_dimensions_on_lavapipe():
    from tests.conformance.runtimes import provision

    if not all(lowering.can_lower(language) for language in ("hlsl", "wgsl")):
        pytest.skip("needs DXC and naga")
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("needs spirv-as and spirv-val")
    runtime = provision(HOST)
    if not runtime.available:
        pytest.skip(runtime.reason)

    (partner,) = (
        f for f in features.load("wgsl", offline=True) if f.name == "arrayLength"
    )
    jobs = []
    for feature, direction in _routes():
        if direction == PAIR:
            row = pairs.run_pair(feature, "hlsl", "wgsl", partner)
        else:
            generate = runner.run_input if direction == "input" else runner.run_output
            row = generate(feature, "hlsl")
        assert row.outcome == "supported" and len(row.sources) == 2
        jobs.append(row)

    def insert(source, instruction):
        store = "outp[i] = "
        assert source.count(store) == 1
        return source.replace(store, instruction + " " + store)

    faults = []
    for row in jobs:
        if (row.feature.group, row.direction) not in (
            ("ByteAddressBuffer", "input"),
            ("RWByteAddressBuffer", "output"),
            ("RWStructuredBuffer", PAIR),
        ):
            continue
        original, target = row.sources
        raw = "ByteAddress" in row.feature.name
        old = 28 if raw else 7
        size = 52 if raw else 13
        fixed = f"a0 = {old}u;"
        mask = f"a0 = a0 & {31 if raw else 7}u;"
        word = "a0" if raw else "a1"
        bit = f"if (a0 == {size}u) {{ {word} = {word} ^ 1u; }}"
        write = f"if (a0 == {size}u) {{ fin[2] = -9.0; }}"
        for source_change, output_change in (
            ("", mask),
            ("", bit),
            ("", write),
            (fixed, fixed),
            (fixed, bit),
            (write, ""),
        ):
            faults.append(
                replace(
                    row,
                    sources=(
                        insert(original, source_change) if source_change else original,
                        insert(target, output_change) if output_change else target,
                    ),
                )
            )
    assert len(jobs) == 16 and len(faults) == 18
    results, used = execution.run(jobs + faults, runtimes=HOST, workers=1)
    assert used == [HOST] and len(results) == len(jobs) + len(faults)
    for good in results[: len(jobs)]:
        assert (good.outcome, good.runtime) == ("supported", HOST), good
    for i in range(len(jobs), len(results), 6):
        masked, flipped, overwritten, shared, crossed, damaged = results[i : i + 6]
        raw = "ByteAddress" in masked.feature.name
        for wrong in (masked, flipped, overwritten):
            assert (wrong.outcome, wrong.runtime) == ("wrong", HOST), wrong
        assert f"word {1 if raw else 2}," in masked.detail
        assert f"word {1 if raw else 3}," in flipped.detail
        assert "into its input buffer" in overwritten.detail
        for invalid in (shared, crossed, damaged):
            assert invalid.outcome == "supported" and not invalid.runtime, invalid
        assert (
            shared.unrun == crossed.unrun
            and "buffer dimensions, reference " in shared.unrun
        )
        assert "changed an input or the output guard" in damaged.unrun
