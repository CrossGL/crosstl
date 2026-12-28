"""A valid compute kernel can still lose a generated probe's output."""

from dataclasses import replace

import pytest

from tools.coverage import (
    entries,
    execution,
    issues,
    opencl_compute,
    pairs,
    report,
    runner,
    validators,
)
from tools.coverage.model import Feature

NATIVE = """__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void probe(__global int* iin, __global float* outp) {
    uint i = get_global_id(0);
    outp[i] = (float)iin[i];
}
"""
NO_WRITE = NATIVE.replace("outp[i] = (float)iin[i];", "int a = iin[i];")
NO_SLOT = NO_WRITE.replace(", __global float* outp", "")
READ_ONLY = NO_WRITE.replace("float* outp", "const float* outp")
WIDE = NATIVE.replace("float* outp", "float2* outp")
EMPTY = NATIVE.partition("{")[0] + "{ /* outp[i] = 1; */ return; }\n"


@pytest.mark.parametrize(
    "source", [NO_SLOT, READ_ONLY, WIDE, WIDE.replace("outp", "result")]
)
def test_scalar_output_layout_losses_are_identifiable_without_a_device(source):
    assert opencl_compute.output_difference(NATIVE, source)


@pytest.mark.parametrize("source", [NO_SLOT, READ_ONLY, WIDE, EMPTY])
def test_clang_accepts_a_kernel_that_lost_the_output_in_both_directions(
    monkeypatch, source
):
    if not validators.available("opencl"):
        pytest.skip("requires clang")
    assert validators.validate("opencl", source, "compute").accepted
    original = runner.translate

    def altered(text, suffix, target, backend):
        if target == "opencl":
            return source
        return original(text, suffix, target, backend)

    monkeypatch.setattr(runner, "translate", altered)
    feature = Feature("opencl", "operator", "integer-arithmetic", None)
    if source == EMPTY:
        peer = replace(feature, language="hlsl")
        pair = pairs.run_pair(peer, "hlsl", "opencl", feature)
        assert pair.outcome == "wrong" and entries.OUTPUT in pair.detail
    for run in (runner.run_output, runner.run_input):
        result = run(feature, "opencl")
        assert result.outcome == "wrong", result.detail
        assert entries.OUTPUT in result.detail
        assert not execution.executable(result)
        assert not result.runtime and not result.runtime_failures
        data = report.build([result], ["opencl"], [result.direction], execute=True)
        actions = issues.plan(data, [])
        [bug] = [a for a in actions if a.key.startswith("wrong/")]
        assert "clang accepts" in bug.body and "output" in bug.body
        assert "--execute" not in bug.body
        applied = issues.applied([], [(a, n) for n, a in enumerate(actions, 1)])
        assert not any(a.key == bug.key for a in issues.plan(data, applied))
        for outcome, expected in (("untested", []), ("supported", ["close"])):
            next_result = replace(result, outcome=outcome, detail="")
            replay = report.build([next_result], ["opencl"], [result.direction])
            assert [
                a.kind for a in issues.plan(replay, applied) if a.key == bug.key
            ] == expected


@pytest.mark.parametrize(
    "translation",
    [
        NATIVE,
        NATIVE.replace("iin", "values").replace("outp", "result"),
        NATIVE.replace("outp[i]", "*(outp + i)"),
        NATIVE.replace("get_global_id(0)", "get_local_id(0)"),
        NATIVE.replace("1, 1, 1", "8, 1, 1"),
        NATIVE.replace("outp[i]", "outp[i + 1u]"),
        NATIVE.replace("float* outp", "int* outp"),
        WIDE.replace("outp[i]", "((__global float*)outp)[i]"),
        WIDE.replace("outp[i]", "outp[i / 2u]"),
        WIDE.replace("outp[i]", "i /= 2u; outp[i]"),
        WIDE.replace("outp[i]", "if (i < 3u) outp[i]"),
        WIDE.replace("outp[i]", "/* outp[i] = 1; */ ((global float*)outp)[i]"),
        READ_ONLY.replace("int a = iin[i];", "((__global float*)outp)[i] = iin[i];"),
        NO_SLOT + NATIVE.replace("probe(", "other("),
        NO_WRITE,  # Same launch layout. The runtime can compare these unwritten words.
    ],
)
def test_alternate_code_and_unsupported_dispatches_are_not_proof_of_loss(translation):
    assert not opencl_compute.output_difference(NATIVE, translation)


@pytest.mark.parametrize("native", [NO_WRITE, NO_SLOT, READ_ONLY, WIDE, EMPTY])
def test_an_unrecognised_native_layout_cannot_prove_the_translation_lost_a_slot(native):
    assert not opencl_compute.output_difference(native, NO_SLOT)
