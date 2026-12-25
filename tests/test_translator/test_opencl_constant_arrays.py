"""Program constants of array type in OpenCL C output, where they are in the ``__constant`` address space."""

from __future__ import annotations

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen.opencl_codegen import OpenCLCodeGen
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

SHADER = """
const float[4] WEIGHTS = {0.125, 0.25, 0.5, 1.0};
float total(float[4] v) { return v[0] + v[3]; }
@compute
@workgroup_size(1)
fn probe(@group(0) @binding(0) var<storage, read_write> outp: array<float>) {
    %s
}
"""


def _opencl(statements):
    return OpenCLCodeGen().generate(parse(SHADER % statements))


def test_a_constant_array_is_copied_into_a_local():
    code = _opencl("float[4] table = WEIGHTS; table[0] = 7.0; outp[0] = total(table);")
    assert "table[cgl_i0] = WEIGHTS[cgl_i0];" in code


def test_a_constant_array_passed_by_value_is_refused():
    with pytest.raises(OpenCLLoweringRefused, match="__constant memory"):
        _opencl("outp[0] = total(WEIGHTS);")
