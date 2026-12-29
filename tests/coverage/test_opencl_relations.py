"""Check both outcomes of OpenCL scalar predicates on the actual coverage rows."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, opencl_relations, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Type

HEADER = """
// OpenCL v1.1/1.2/2.0 s6.13.6 - Relational Functions
int __ovld all(int);
int __ovld any(int);
int __ovld isfinite(float);
int __ovld isinf(float);
int __ovld isnan(float);
int __ovld isnormal(float);
int __ovld signbit(float);
int __ovld isequal(float,float);
int __ovld isnotequal(float,float);
int __ovld isless(float,float);
int __ovld islessequal(float,float);
int __ovld isgreater(float,float);
int __ovld isgreaterequal(float,float);
int __ovld islessgreater(float,float);
int __ovld isordered(float,float);
int __ovld isunordered(float,float);
float __ovld select(float,float,int);
float __ovld bitselect(float,float,float);
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


def _row(name, direction="input"):
    f = FEATURES[name]
    native = probes.build(f, "opencl").source
    if direction == "input":
        cgl = runner.translate(native, ".cl", "cgl", "opencl")
    else:
        cgl = probes.build(f, "crossgl").source
    translated = runner.translate(cgl, ".cgl", "opencl", "cgl")
    return Result(f, direction, "supported", sources=(native, translated))


def _words(name):
    _, expected = opencl_relations.prepare(name, execution.THREADS + execution.SPAN)
    return expected[: execution.THREADS]


@pytest.mark.parametrize("name", sorted(FEATURES))
def test_each_predicate_sees_both_outcomes_and_selection_preserves_bits(name):
    for direction in ("input", "output"):
        assert execution.executable(_row(name, direction))
    words = _words(name)
    assert execution._UNWRITTEN not in words
    if name == "select":
        assert tuple(words[:3]) == (0x80000000, 0x80000000, 0x80800000)
    elif name == "bitselect":
        assert words[0] == 0x3F800001
        assert np.isfinite(words.view(np.float32)).all()
        assert (np.abs(words.view(np.float32)) >= np.finfo(np.float32).tiny).all()
    else:
        assert set(words) == {0, 1}


def test_equal_zeros_and_unordered_pairs_distinguish_similar_predicates():
    assert tuple(_words("signbit")[:2]) == (0, 1)
    assert tuple(_words("isnormal")[:4]) == (0, 0, 1, 1)
    assert tuple(_words("isfinite")[12:17]) == (0, 0, 0, 0, 0)
    assert tuple(_words("isinf")[12:17]) == (1, 1, 1, 1, 0)
    assert tuple(_words("any")[:3]) == tuple(_words("all")[:3]) == (0, 0, 1)
    for name in ("isequal", "isgreaterequal", "islessequal", "isordered"):
        assert _words(name)[0] == 1
        assert not _words(name)[15:19].any()
    assert _words("isnotequal")[15:19].all()
    assert not _words("islessgreater")[15:19].any()


def test_wrong_overloads_and_unknown_signbit_helpers_are_not_dispatched():
    row = _row("signbit")
    n, t = row.sources
    signature = replace(row.feature.signature, params=(Param(Type("int")),))
    assert not execution.executable(
        replace(row, feature=replace(row.feature, signature=signature))
    )
    for changed in ("unsafe(x)", "((uint*)x)[0]", "x; barrier(1); return x"):
        altered = t.replace("as_uint(x)", changed)
        assert altered != t
        assert not execution.executable(replace(row, sources=(n, altered)))


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL"
)
def test_pocl_rejects_constant_predicates_and_loss_of_signed_zero():
    rows = []
    for name, mutation in (
        ("isnan", "0"),
        ("isgreater", "a0 >= a1"),
        ("signbit", "a0 < 0"),
        ("select", "r == 0.0f ? 0.0f : r"),
    ):
        row = _row(name)
        n, t = row.sources
        store = "outp[i] = r;"
        altered = f"outp[i] = {mutation};"
        rows.extend(
            [
                row,
                replace(row, sources=(n, t.replace(store, altered))),
                replace(row, sources=(n.replace(store, altered), t)),
            ]
        )
    results, _ = execution.run(rows, "opencl-pocl", workers=1)
    for i in range(0, len(rows), 3):
        good, wrong, reference = results[i : i + 3]
        assert good.runtime == wrong.runtime == "opencl-pocl"
        assert good.outcome == reference.outcome == "supported"
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
        assert not reference.runtime and opencl_relations.MISMATCH in reference.unrun
