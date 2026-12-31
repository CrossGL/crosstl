"""Replay the Rust/OpenCL pair on machines with both toolchains and devices."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, pairs, probes, validators
from tools.coverage import vulkan_to_opencl as host
from tools.coverage.model import DirectCompute, Feature


def _pair(category, name, operations):
    feature = Feature("rust", category, name, None, operations)
    original = probes.build(feature, "rust")
    assert original.source == validators.host_sized_rust(original.source)
    validation = validators.validate("rust", original.source, "compute", original.entry)
    assert validation.accepted, validation.log
    row = pairs.run_pair(feature, "rust", "opencl", replace(feature, language="opencl"))
    assert row.validator == "clang" and row.sources[0] == original.source
    assert execution.executable(row)
    return row


def _changed(row, before, after):
    source, kernel = row.sources
    assert before in kernel
    return replace(row, sources=(source, kernel.replace(before, after)))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires rust-gpu, lavapipe and PoCL",
)
def test_rust_slice_arguments_on_lavapipe_and_pocl(monkeypatch):
    # The scheduled translation matrix provisions Rust after the OpenCL row checks.
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    array = _pair("type", "array-initializer", "OpTypeArray OpConstantComposite")
    logic = _pair("control-flow", "short-circuit-logic", "OpLogicalAnd OpLogicalOr")
    vector = _pair("type", "vector-dynamic-index", "OpTypeVector OpAccessChain")
    constants = _pair("type", "const-local", "OpConstant")
    wrapped = _pair("operator", "unsigned-wraparound", "OpIAdd OpIMul OpISub")
    high = next(
        line
        for line in wrapped.sources[1].splitlines()
        if "outp[(i + ((uint)(192)))] =" in line
    )
    bad = _changed(array, "8.0f", "9.0f")
    original = array.sources[0].replace("8.0", "9.0")
    assert original != array.sources[0]
    both = replace(
        bad,
        sources=(original, bad.sources[1]),
        direct=DirectCompute(array.feature, original),
    )
    store = next(line for line in array.sources[1].splitlines() if "outp[i] =" in line)
    cases = [
        (array, ""),
        (logic, ""),
        (vector, ""),
        (constants, ""),
        (wrapped, ""),
        (_changed(wrapped, high, ""), "Word 192:"),
        (bad, "Word 3:"),
        (_changed(array, store, ""), "Word 0:"),
        (_changed(logic, "> 1.0f", ">= 1.0f"), "Word 3:"),
        (_changed(constants, "3.0f", "4.0f"), "Word"),
        (_changed(vector, "100.0f", "101.0f"), "Word"),
        (both, "native probe diverged"),
        (_changed(array, "const int* iin", "int* iin"), "unverified OpenCL"),
        (_changed(array, "iin[i]", "iin[0]"), "unverified OpenCL"),
    ]
    rows, used = execution.run([row for row, _ in cases], host.RUNTIME, workers=1)
    assert set(used) == set(host.DEVICES)
    assert not execution.idle(rows, runtimes=host.RUNTIME)
    assert {
        "rust-gpu",
        "spirv-as",
        "spirv-dis",
        "spirv-val",
        "clang",
    } <= execution.comparison_tools(rows)
    for (submitted, reason), result in zip(cases, rows, strict=True):
        assert result.sources == submitted.sources
        if reason.startswith(("native ", "unverified ")):
            assert reason in result.unrun and not result.runtime, result
        else:
            assert result.runtime == host.RUNTIME
            assert result.outcome == ("wrong" if reason else "supported")
            assert reason in result.detail
