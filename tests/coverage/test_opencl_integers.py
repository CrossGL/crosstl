"""Exercise the signed high words, saturation limits and legal 24-bit domain."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, opencl_compute, opencl_integers, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Param, Result, Signature, Type

HEADER = """
// OpenCL v1.1/1.2/2.0 s6.13.3 - Integer Functions
uint __ovld abs(int);
uint __ovld abs_diff(int,int);
int __ovld add_sat(int,int);
int __ovld clz(int);
int __ovld ctz(int);
int __ovld hadd(int,int);
int __ovld mad24(int,int,int);
int __ovld mad_hi(int,int,int);
int __ovld mad_sat(int,int,int);
int __ovld mul24(int,int);
int __ovld mul_hi(int,int);
int __ovld popcount(int);
int __ovld rhadd(int,int);
int __ovld rotate(int,int);
int __ovld sub_sat(int,int);
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}
LO, HI = -(1 << 31), (1 << 31) - 1


def _row(name):
    f = FEATURES[name]
    native = probes.build(f, "opencl").source
    cgl = runner.translate(native, ".cl", "cgl", "opencl")
    translated = runner.translate(cgl, ".cgl", "opencl", "cgl")
    return Result(f, "input", "supported", sources=(native, translated))


@pytest.mark.parametrize(
    "name,args,word",
    [
        ("abs", (LO,), 0x80000000),
        ("abs_diff", (HI, LO), 0xFFFFFFFF),
        ("add_sat", (HI, HI), HI),
        ("sub_sat", (LO, HI), 0x80000000),
        ("mad_sat", (HI, LO, 2), 0x80000000),
        ("clz", (0,), 32),
        ("ctz", (LO,), 31),
        ("popcount", (-1,), 32),
        ("rotate", (LO, 1), 1),
        ("hadd", (LO, -1), 0xBFFFFFFF),
        ("rhadd", (LO, -1), 0xC0000000),
        ("mul_hi", (HI, LO), 0xC0000000),
        ("mad_hi", (HI, LO, 2), 0xC0000002),
        ("mul24", (-(1 << 23), 255), 0x80800000),
        ("mad24", ((1 << 23) - 1, -255, 1), 0x80800100),
    ],
)
def test_the_dispatched_inputs_cover_the_edge_word(name, args, word):
    row = _row(name)
    assert execution.executable(row)
    (data,), expected = opencl_integers.prepare(
        name, execution.THREADS + execution.SPAN
    )
    assert execution._UNWRITTEN not in expected
    assert any(
        tuple(data[i : i + len(args)]) == args and result == word
        for i, result in enumerate(expected[: execution.THREADS])
    )


@pytest.mark.parametrize("name", ["mul24", "mad24", "mad_hi"])
def test_sliding_integer_arguments_stay_in_the_defined_domain(name):
    (data,), _ = opencl_integers.prepare(name, execution.THREADS + execution.SPAN)
    words = data.tolist()
    for a, b, c in zip(words, words[1:], words[2:]):
        if name == "mad_hi":
            assert LO <= ((a * b) >> 32) + c <= HI
        else:
            assert -(1 << 23) <= a < (1 << 23)
            assert -(1 << 23) <= b < (1 << 23)
            assert LO <= a * b <= HI
            assert LO <= a * b + c <= HI


def test_integer_helpers_require_the_original_scalar_type_and_bounded_layout():
    row = _row("clz")
    native, generated = row.sources
    assert execution.executable(row)
    wrong = Signature(Type("int"), (Param(Type("uint")),))
    assert not execution.executable(
        replace(row, feature=replace(row.feature, signature=wrong))
    )
    for code in (
        generated.replace("    uint bits", "    uint* bits"),
        generated.replace("    uint bits", "    uint bits[3]; uint bits"),
        generated.replace("return 31", "return unsafe() + 31"),
        generated.replace("return 31", "while (x) {} return 31"),
        generated.replace("outp[i]", "outp[i+9]"),
        "#define bits x\n" + generated,
    ):
        assert code != generated
        assert not execution.executable(replace(row, sources=(native, code)))
    lost = generated.replace(", __global int* outp", "").replace("outp[i] = r;", "")
    assert "omits the final output" in opencl_compute.output_difference(native, lost)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL"
)
def test_boundary_inputs_detect_a_missing_high_product_and_lost_saturation():
    rows = []
    for name, call, changed in (
        ("mul_hi", "mul_hi(a0, a1)", "0"),
        ("add_sat", "add_sat(a0, a1)", "as_int(as_uint(a0) + as_uint(a1))"),
    ):
        good = _row(name)
        native, generated = good.sources
        assert call in native and call in generated
        rows.extend(
            [
                good,
                replace(good, sources=(native, generated.replace(call, changed))),
                replace(good, sources=(native.replace(call, changed), generated)),
            ]
        )
    results, _ = execution.run(rows, "opencl-pocl", workers=1)
    for i in (0, 3):
        good, wrong, reference = results[i : i + 3]
        assert good.runtime == wrong.runtime == "opencl-pocl"
        assert good.outcome == reference.outcome == "supported"
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
        assert not reference.runtime and opencl_integers.MISMATCH in reference.unrun
