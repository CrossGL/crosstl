"""Prove the native desktop GLSL words before crediting a PoCL translation."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution
from tools.coverage import glsl_to_opencl as host
from tools.coverage import opencl_compute, pairs, probes, validators
from tools.coverage.model import PAIR, DirectCompute, Feature, Result

ARRAY = Feature(
    "glsl", "type", "array-initializer", None, "OpTypeArray OpConstantComposite"
)
LOGIC = Feature(
    "glsl", "control-flow", "short-circuit-logic", None, "OpLogicalAnd OpLogicalOr"
)


def _row():
    source = probes.build(ARRAY, "glsl").source
    return Result(
        ARRAY,
        PAIR,
        "supported",
        into="opencl",
        sources=(source, "kernel"),
        direct=DirectCompute(ARRAY, source),
    )


def test_only_unmodified_glsl_460_work_items_are_eligible():
    row = _row()
    source, kernel = row.sources
    partner = replace(ARRAY, language="opencl")
    assert host.matches(ARRAY, partner) and execution.executable(row)
    assert not execution.unlowered([row])
    for other in (
        replace(partner, stage="fragment"),
        replace(partner, category="operator"),
        replace(partner, group=""),
        replace(partner, target="vulkan"),
        replace(partner, name="array"),
    ):
        assert not host.matches(ARRAY, other)
    for change in (
        dict(direct=None),
        dict(sources=(source + "\n", kernel)),
        dict(storage_offset=1),
        dict(reference="opencl"),
        dict(partner_target="vulkan"),
    ):
        assert not host.accepts(replace(row, **change))
    for before, after in (
        ("460", "450 core"),
        ("460", "320 es"),
        ("binding = 0", "binding = 1"),
        ("local_size_x = 1", "local_size_x = 2"),
        ("iin[i]", "iin[0]"),
        ("int iin[]", "float iin[]"),
        ("outp[i]", "outp[i+1u]"),
        ("void main()", "uniform float extra;\nvoid main()"),
    ):
        assert before in source
        changed = source.replace(before, after)
        assert not host.accepts(
            replace(
                row, sources=(changed, kernel), direct=DirectCompute(ARRAY, changed)
            )
        )


def test_incomplete_or_disagreeing_device_evidence_cannot_validate_a_pair():
    record = dict(
        case="glsl-8",
        route="reference",
        target="spirv",
        config="strict",
        runtime=host.DEVICES[0],
        outcome="preserved",
        execution=dict(runtime=host.DEVICES[0], status="executed", device="llvmpipe"),
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )
    capture = {"glsl-8": (np.arange(64, dtype=np.uint32), True)}
    assert host._receipt(record, capture)["words"] == list(range(64))
    for key in (
        "case",
        "runtime",
        "target",
        "route",
        "execution",
        "config",
        "numericalMatch",
        "inputUnchanged",
        "outputGuardIntact",
    ):
        assert host._receipt({**record, key: None}, capture).get("unrun"), key
    for field in ("runtime", "status", "device"):
        changed = {**record, "execution": {**record["execution"], field: ""}}
        assert host._receipt(changed, capture).get("unrun")
    for key in ("inputUnchanged", "outputGuardIntact"):
        assert (
            host._receipt({**record, key: False}, capture).get("wrong")
            == execution._BROKEN["memory-corruption"]
        )
    assert host._receipt(record, {}).get("unrun")
    assert host._receipt(
        {**record, "outcome": "diverged", "numericalMatch": False}, capture
    ).get("unrun")


def test_unavailable_native_compiler_keeps_the_pair_idle(monkeypatch):
    row = _row()
    monkeypatch.setattr(host.lowering, "can_lower", lambda lang: False)
    monkeypatch.setattr(
        opencl_compute, "_batch", lambda _: pytest.fail("ran target without GLSL")
    )
    (missing,), used = execution.run([row], host.RUNTIME)
    assert not used and not missing.runtime and "spirv-dis" in missing.unrun
    assert execution.idle([missing]) == ["glsl to opencl"]
    for runtime in host.DEVICES + ("opengles-llvmpipe-to-opencl-pocl",):
        (skipped,), used = execution.run([row], runtime)
        assert not used and not skipped.runtime and skipped.unrun == host.NOT_SELECTED
        assert not execution.idle([skipped])


def _pair(feature):
    native = probes.build(feature, "glsl")
    assert validators.validate("glsl", native.source, "compute", native.entry).accepted
    row = pairs.run_pair(feature, "glsl", "opencl", replace(feature, language="opencl"))
    assert execution.executable(row) and row.sources[0] == native.source
    return row


def _controls():
    row = _pair(ARRAY)
    source, kernel = row.sources
    yield row, ""
    yield _pair(LOGIC), ""
    store = next(line for line in kernel.splitlines() if "b1[i] = " in line)
    for before, after, expected in (
        ("8.0f", "9.0f", "Word 3:"),
        (store, "", "Word 0:"),
        (store, store + " b0[i]++;", execution._BROKEN["memory-corruption"]),
        ("b1[i]", "b1[0]", "unverified OpenCL"),
    ):
        assert before in kernel
        yield replace(row, sources=(source, kernel.replace(before, after))), expected
    # Matching incorrect devices cannot be their own reference.
    changed = source.replace("8.0", "9.0")
    assert changed != source
    yield (
        replace(
            row,
            sources=(changed, kernel.replace("8.0f", "9.0f")),
            direct=DirectCompute(ARRAY, changed),
        ),
        "native probe diverged",
    )
    changed = source.replace("outp[i] =", "iin[i]++; outp[i] =")
    yield (
        replace(row, sources=(changed, kernel), direct=DirectCompute(ARRAY, changed)),
        "native probe changed",
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires lavapipe and PoCL"
)
def test_scalar_words_and_conditional_stores_on_lavapipe_and_pocl(monkeypatch):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    cases = list(_controls())
    results, used = execution.run(
        [row for row, _ in cases], ",".join(host.DEVICES), workers=1
    )
    assert len(results) == len(cases) and set(used) == set(host.DEVICES)
    assert {
        "glslangValidator",
        "spirv-dis",
        "spirv-as",
        "spirv-val",
        "clang",
    } <= execution.comparison_tools(results)
    for (sent, reason), result in zip(cases, results):
        assert result.sources == sent.sources
        if reason.startswith(("native ", "unverified ")):
            assert not result.runtime and reason in result.unrun, result
            if reason.startswith("native "):
                assert result.unrun.startswith(f"on {host.RUNTIME},")
        else:
            assert result.runtime == host.RUNTIME
            assert result.outcome == ("wrong" if reason else "supported"), result
            assert reason in result.detail
