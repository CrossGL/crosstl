"""``isfinite`` of doubles in GLSL output, and array sizes written with unsigned literals."""

import pytest

import crosstl
from crosstl.translator.codegen.array_utils import evaluate_literal_int_expression
from tools.coverage import validators

KERNEL = """#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void f(__global const double* a, __global int* r) {
    size_t i = get_global_id(0);
    r[i] = isfinite(a[i]);
}
"""

SHADER = """
shader S {
    RWStructuredBuffer<dvec3> values @binding(0);
    RWStructuredBuffer<int> results @binding(1);
    compute { layout(local_size_x = 1) in; void main(uvec3 id @gl_GlobalInvocationID) {
        bvec3 finite = isfinite(values[id.x]);
        results[id.x] = all(finite) ? 1 : 0;
    } }
}
"""


@pytest.mark.parametrize(
    "suffix,source,written",
    [
        ("cl", KERNEL, "unpackDouble2x32(a[i]).y & 0x7ff00000u) != 0x7ff00000u"),
        ("cgl", SHADER, "lessThanEqual(abs(values[id.x]), dvec3(1.7976931"),
    ],
)
def test_isfinite_of_doubles(tmp_path, suffix, source, written):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert written in code.replace("gl_GlobalInvocationID.x", "id.x")
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "text,value",
    [
        ("(N * 2u)", 8),
        ("N - 1u", 3),
        ("1u - N", None),
        ("4294967295u + 1u", None),
        ("~0u", None),
        ("N2u", None),
    ],
)
def test_unsigned_literals_in_array_sizes(text, value):
    assert evaluate_literal_int_expression(text, {"N": 4}) == value
