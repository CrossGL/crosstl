"""Compare the real packed dot probes, including both generated helper forms."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, opencl_compute, opencl_packed_dot, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Result, Type

HEADER = """
#if defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
int __ovld dot_4x8packed_ss_int(uint,uint);
int __ovld dot_4x8packed_su_int(uint,uint);
int __ovld dot_4x8packed_us_int(uint,uint);
uint __ovld dot_4x8packed_uu_uint(uint,uint);
int __ovld dot_acc_sat_4x8packed_ss_int(uint,uint,int);
int __ovld dot_acc_sat_4x8packed_su_int(uint,uint,int);
int __ovld dot_acc_sat_4x8packed_us_int(uint,uint,int);
uint __ovld dot_acc_sat_4x8packed_uu_uint(uint,uint,uint);
#endif
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


def _row(name, direction):
    f = FEATURES[name]
    native = probes.build(f, "opencl").source
    if direction == "input":
        cgl = runner.translate(native, ".cl", "cgl", "opencl")
    else:
        cgl = probes.build(f, "crossgl").source
    translated = runner.translate(cgl, ".cgl", "opencl", "cgl")
    return Result(f, direction, "supported", sources=(native, translated))


@pytest.mark.parametrize(
    "name,first",
    [
        ("dot_4x8packed_ss_int", 0xFFFF0200),
        ("dot_4x8packed_su_int", 0xFFFF0200),
        ("dot_4x8packed_us_int", 0xFE00),
        ("dot_4x8packed_uu_uint", 0xFE00),
        ("dot_acc_sat_4x8packed_ss_int", 0x80000000),
        ("dot_acc_sat_4x8packed_su_int", 0x80000000),
        ("dot_acc_sat_4x8packed_us_int", 0x8000FE00),
        ("dot_acc_sat_4x8packed_uu_uint", 0x7F807D7F),
    ],
)
def test_packed_operands_and_limits_in_both_directions(name, first):
    for direction in ("input", "output"):
        assert execution.executable(_row(name, direction))
    inputs, expected = opencl_packed_dot.prepare(
        name, execution.THREADS + execution.SPAN
    )
    assert tuple(inputs[-1][:3]) == (0x80808080, 0x7F7F7F7F, 0x7F7F7F7F)
    assert expected[0] == first
    assert execution._UNWRITTEN not in expected
    if "acc_sat" in name:
        limits = {0xFFFFFFFF} if name.endswith("_uint") else {0x80000000, 0x7FFFFFFF}
        assert limits <= set(expected[: execution.THREADS])


def test_unknown_overloads_storage_and_helper_code_are_not_dispatched():
    name = "dot_acc_sat_4x8packed_us_int"
    row = _row(name, "input")
    native, imported = row.sources
    _, output = _row(name, "output").sources
    f = row.feature
    signature = replace(f.signature, result=Type("uint"))
    for feature in (
        replace(f, signature=signature),
        replace(f, name="dot_acc_sat"),
        replace(f, group="as-type"),
    ):
        assert not execution.executable(replace(row, feature=feature))
    for source, before, after in (
        (imported, "return add_sat", "return ((int*)x)[y] + add_sat"),
        (imported, "return add_sat", "return unknown() + add_sat"),
        (imported, "iin[(i + 0u)]", "iin[i + x]"),
        (output, "#else", "#else\n#define x y"),
        (output, "int4 p =", "int4 p[4] ="),
        (output, "__global int* iin", "__global uint* iin"),
    ):
        mutated = source.replace(before, after)
        assert source != mutated
        assert not execution.executable(replace(row, sources=(native, mutated)))
    lost = output.replace(", __global int* outp", "").replace("outp[i] = r;", "")
    assert "omits the final output" in opencl_compute.output_difference(native, lost)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL"
)
def test_device_distinguishes_operand_order_accumulation_and_reference_failure():
    rows = []
    for name, direction, call, change in (
        ("dot_4x8packed_su_int", "input", "(a0, a1)", "(a1, a0)"),
        ("dot_acc_sat_4x8packed_uu_uint", "output", ", a2)", ", 0)"),
    ):
        row = _row(name, direction)
        n, t = row.sources
        rows.extend(
            [
                row,
                replace(row, sources=(n, t.replace(call, change))),
                replace(row, sources=(n.replace(call, change), t)),
                replace(row, sources=(n.replace(name, "unavailable"), t)),
            ]
        )
    results, _ = execution.run(rows, "opencl-pocl", workers=1)
    for i in (0, 4):
        good, wrong, reference, missing = results[i : i + 4]
        assert good.runtime == wrong.runtime == "opencl-pocl"
        assert good.outcome == reference.outcome == missing.outcome == "supported"
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
        assert not reference.runtime and opencl_packed_dot.MISMATCH in reference.unrun
        assert not missing.runtime and "native probe failed" in missing.unrun
