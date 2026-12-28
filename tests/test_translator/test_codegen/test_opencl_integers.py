"""OpenCL C has native fixed-width integer operations."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from tests.test_translator.test_fixed_width_math import CALLS, PREFIX, program

from .opencl_check import translate


def test_fixed_width_arithmetic_needs_no_helpers(tmp_path):
    code = translate(tmp_path, program(CALLS), "probe.cgl")
    assert PREFIX not in code
    for name in (
        "abs_diff",
        "add_sat",
        "sub_sat",
        "mad_sat",
        "mul_hi",
        "mad_hi",
        "hadd",
        "rhadd",
        "rotate",
        "mul24",
        "mad24",
    ):
        assert f"{name}(" in code


def test_zero_counts_and_absolute_difference_have_the_right_types(tmp_path):
    code = translate(
        tmp_path,
        program(
            "ivec2 values = ivec2(a, b); "
            "ivec2 counts = clz(values) + ctz(values); "
            "uvec2 differences = absdiff(values, ivec2(0)); "
            "o[0] = counts.x; u[0] = differences.y;"
        ),
        "probe.cgl",
    )
    assert "clz(values)" in code and "ctz(values)" in code
    assert "uint2 differences = abs_diff(" in code


@pytest.mark.parametrize(
    "expression",
    ("clz(1.0)", "addsat(a, p)", "rotate(a, vec2(1.0))", "madhi(a, b)"),
)
def test_unmatched_overloads_are_refused(tmp_path, expression):
    with pytest.raises(OpenCLLoweringRefused):
        translate(tmp_path, program(f"o[0] = {expression};"), "probe.cgl")
