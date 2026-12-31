"""Check the rounded summaries of indexed array and vector writes."""

import os
import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    gles_compute,
    issues,
    opencl_compute,
    probes,
    report,
    rounded_sums,
    runner,
)
from tools.coverage.model import Result
from tools.tracker.sources import probes as tracked_probes

from .construct_grammar import construct_feature
from .issue_cases import issues_after

NAME = rounded_sums.NESTED
THREADS = execution.THREADS


def _reference(*data, native=None, name=NAME):
    return rounded_sums.reference(
        name,
        data,
        THREADS,
        THREADS * execution.WORDS,
        execution._UNWRITTEN,
        native=native,
    )


def test_both_rows_keep_the_original_sum_for_each_allowed_rounding():
    def rounded(number):
        return struct.unpack("f", struct.pack("f", number))[0]

    fin, iin = execution.inputs("fin"), execution.inputs("iin")
    reference = _reference(fin, iin)
    actual = np.full_like(reference.fused, execution._UNWRITTEN)
    different = []
    for i in range(THREADS):
        a = [[0, 1, 2], [3, 4, 5]]
        a[iin[i] & 1][2] = float(fin[i])
        first, second = a[1][2] * 100, a[0][2] * 10
        separate = rounded(rounded(rounded(first) + rounded(second)) + a[1][0])
        fused = rounded(rounded(first + second) + a[1][0])
        assert reference.fused.view(np.float32)[i] == fused
        assert reference.separate.view(np.float32)[i] == separate
        if fused != separate:
            different.append(i)
        actual.view(np.float32)[i] = separate if i % 2 else fused
    assert different == [0, 27, 37, 43]
    assert reference.check(actual) == (True, {})
    for baseline in (reference.fused[:THREADS], reference.separate):
        actual[:THREADS] = baseline
        for i in range(THREADS):
            actual.view(np.float32)[i] = 1024
            assert not reference.check(actual)[0]
            assert execution.difference(
                baseline, actual[:THREADS], within=execution._ROUNDING
            )
            actual[i] = baseline[i]
    actual[0] = 0x430491C2
    assert "expected 0x430491c1 or 0x430491c0" in reference.check(actual)[1]["reason"]
    actual[0] = reference.fused[0]
    actual[-1] ^= np.uint32(1)
    assert "untouched padding" in reference.check(actual)[1]["reason"]
    assert not reference.check(actual[:-1])[0]


def test_nested_reference_identifies_both_inputs_and_rejects_uncertain_rounding():
    fin, iin = execution.inputs("fin"), execution.inputs("iin")
    native = ("source", "lowered module")
    ref = _reference(fin, iin, native=native)
    other = iin.copy()
    other[0] ^= 2  # Same row and output, different uploaded words.
    alternative = _reference(fin, other, native=native)
    assert np.array_equal(ref.fused, alternative.fused)
    assert ref.rule != alternative.rule
    assert ref.rule != _reference(fin, iin, native=("source", "other")).rule
    assert _reference(iin, fin) is None
    assert _reference(fin) is None
    assert _reference(fin, other[:-1]) is None
    assert _reference(fin, iin.astype(np.uint32)) is None
    # A guard lane would admit a third result if the +3 were done first.
    fin[0], iin[0] = fin[70], iin[70]
    assert _reference(fin, iin) is None


@pytest.mark.parametrize(
    "language,host,old,new",
    [
        ("gles", gles_compute, "int iin", "uint iin"),
        ("gles", gles_compute, "float fin", "int fin"),
        ("gles", gles_compute, "float outp", "int outp"),
        ("opencl", opencl_compute, "int* iin", "uint* iin"),
        ("opencl", opencl_compute, "float* fin", "int* fin"),
        ("opencl", opencl_compute, "float* outp", "int* outp"),
    ],
)
@pytest.mark.parametrize("name", [NAME, rounded_sums.DYNAMIC])
def test_direct_nested_arrays_require_the_original_layout(
    language, host, old, new, name
):
    feature = construct_feature(language, name)
    source = probes.build(feature, language).source
    row = Result(feature, "output", "supported", sources=(source, source))
    assert host.accepts(row)
    changed = source.replace(old, new)
    assert changed != source
    assert not host.accepts(replace(row, sources=(changed, changed)))
    assert not host.accepts(replace(row, feature=replace(feature, category="operator")))


def test_dynamic_vector_keeps_all_four_components_and_the_original_sum():
    def rounded(number):
        return struct.unpack("f", struct.pack("f", number))[0]

    fin, iin = execution.inputs("fin"), execution.inputs("iin")
    reference = _reference(fin, iin, name=rounded_sums.DYNAMIC)
    actual = reference.fused.copy()
    contracted, reordered = [], []
    for i in range(THREADS):
        v = [1, 2, 4, 8]
        k = iin[i] & 3
        v[k] = float(fin[i])
        product = 100 * v[k]
        neighbor = 10 * v[(k + 1) & 3]
        first = rounded(rounded(product + neighbor) + v[0])
        second = rounded(rounded(rounded(product) + neighbor) + v[0])
        x_first = rounded(rounded(rounded(product) + v[0]) + neighbor)
        if first != second:
            contracted.append(i)
        if x_first not in (first, second):
            reordered.append(i)
        assert {first, second, x_first} == {
            reference.fused.view(np.float32)[i],
            reference.separate.view(np.float32)[i],
        }
        actual.view(np.float32)[i] = (first, second, x_first)[i % 3]
    assert contracted == [0, 4, 19, 31, 32, 34, 39, 43, 57]
    assert reordered == [23, 41]
    assert reference.check(actual) == (True, {})
    for baseline in (reference.fused[:THREADS], reference.separate):
        actual[:THREADS] = baseline
        for i in range(THREADS):
            actual.view(np.float32)[i] = 1024
            assert not reference.check(actual)[0]
            assert execution.difference(
                baseline, actual[:THREADS], within=execution._ROUNDING
            )
            actual[i] = baseline[i]
    actual[31] = 0xC0FB9C8D  # Between the two results, matching neither.
    assert not reference.check(actual)[0]
    fin[0], iin[0] = -0.214214, 0  # The three orders give three different words.
    assert _reference(fin, iin, name=rounded_sums.DYNAMIC) is None


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_detects_damage_outside_the_indexed_vector_sum(monkeypatch):
    far = "if (k != 2) { v[(k + 2) & 3] = -35.0f; }"
    back = "if (k != 1) { v[(k + 3) & 3] = -21.0f; }"
    _compare(
        monkeypatch,
        rounded_sums.DYNAMIC,
        "dynamically indexed components",
        (far, back, far + " " + back, "v[k] = 0.0f;"),
    )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL and PoCL"
)
def test_pocl_compares_every_nested_element_after_the_dynamic_write(monkeypatch):
    _compare(
        monkeypatch,
        NAME,
        "nested-array elements",
        (
            "a[0][0] = 99.0f;",
            "a[0][1] = as_float(as_uint(a[0][1]) ^ 1u);",
            "a[1][1] = a[1][0];",
            "a[1][0] = 99.0f;",
        ),
    )


def _compare(monkeypatch, name, rule, mutations):
    monkeypatch.delenv(execution.executed.EXECUTIONS, raising=False)
    monkeypatch.delenv(runner.VERDICTS, raising=False)
    feature = construct_feature("opencl", name)
    (row,) = runner.run([(feature, "input", "opencl")], workers=1)
    assert row.outcome == "supported"
    native, translated = row.sources
    cases = [row]

    def corrupt(program, mutation):
        store = "outp[i] = "
        assert program.count(store) == 1
        return program.replace(store, mutation + "\n    " + store)

    for mutation in mutations:
        bad_native = corrupt(native, mutation)
        bad_output = corrupt(translated, mutation)
        cases.extend(
            [
                replace(row, sources=(native, bad_output)),
                replace(row, sources=(bad_native, translated)),
                replace(row, sources=(bad_native, bad_output)),
            ]
        )
    checked, used = execution.run(cases, opencl_compute.RUNTIME, workers=1)
    assert used == [opencl_compute.RUNTIME] and len(checked) == 13
    assert checked[0].runtime == opencl_compute.RUNTIME
    assert checked[0].outcome == "supported"
    for i in range(1, len(checked), 3):
        assert checked[i].runtime == opencl_compute.RUNTIME
        assert checked[i].outcome == "wrong"
        for result in checked[i + 1 : i + 3]:
            assert not result.runtime and result.outcome == "supported"
            assert f"native {name} wrote" in result.unrun
            assert rule in result.unrun

    def ledger(case):
        return report.build([case], ["opencl"], ["input"], execute=True)

    # A broken native run cannot close a previous translated result.
    broken = ledger(checked[1])
    (bug,) = (a for a in issues.plan(broken, []) if a.key.startswith("wrong/"))
    assert bug.key.startswith("wrong/opencl/input/")
    active = issues_after([bug])
    assert not tracked_probes.rows(broken, "o/r").findings
    for control in checked[2:4]:
        withheld = ledger(control)
        (finding,) = tracked_probes.rows(withheld, "o/r").findings
        assert finding.key == "probe/opencl/runtime/opencl-pocl"
        assert not any(
            a.key.startswith("wrong/") for a in issues.plan(withheld, active)
        )
    actions = issues.plan(ledger(checked[0]), active)
    assert [a.kind for a in actions if a.key == bug.key] == ["close"]
