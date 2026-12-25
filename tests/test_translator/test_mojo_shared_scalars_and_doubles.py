"""A shared scalar of a kernel function, built-in inputs of SPIR-V, and binary64 rounding in Mojo output."""

import math
import shutil
import subprocess

import pytest

import crosstl
from tools.coverage import validators

SHARED = """
kernel void k(device int *o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup int total;
    if (i == 0) { total = 4; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = total;
}
"""

DOUBLES = """
extern "C" __global__ void k(double* o) {
    o[0] = round(o[1]) + sin(o[2]) + cos(o[3]);
    float x = o[4];
    o[5] = x + copysign(1.0, o[6]);
    o[7] = x + cbrt(o[6]) + hypot(x, o[6]) + pow(x, o[6]) + fma(x, o[6], 1.0);
}
"""

INDEX = """#version 450
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer B { uint o[]; };
void main() {
    o[gl_GlobalInvocationID.x] = gl_LocalInvocationID.x + gl_WorkGroupID.x * 10u;
}
"""


def translated(path):
    code = crosstl.translate(str(path), "mojo", format_output=False)
    if not validators.missing("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log + code
    return code


def test_a_shared_scalar_is_an_array_of_one_element(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + SHARED)
    code = translated(path)
    assert "address_space=AddressSpace.SHARED" in code
    assert "total[0] = " in code


def test_binary64_functions_keep_their_type(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(DOUBLES)
    code = translated(path)
    assert "Float64(x) + copysign(" in code
    assert "= round(" not in code


def test_index_built_ins_of_spirv_are_gpu_indices(tmp_path):
    source, module = tmp_path / "kernel.comp", tmp_path / "kernel.spvasm"
    source.write_text(INDEX)
    module.write_text(crosstl.translate(str(source), "vulkan", format_output=False))
    code = translated(module)
    assert "global_idx" in code or "thread_idx" in code


@pytest.mark.skipif(shutil.which("mojo") is None, reason="needs Mojo")
def test_a_double_rounds_halfway_cases_away_from_zero(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text('extern "C" __global__ void k(double* o) { o[0] = round(o[1]); }')
    code = translated(path)
    body = code[code.index("def ") : code.index("# Compute")]
    name = body[len("def ") : body.index("(")]
    values = (2.5, -2.5, 0.49999999999999994, 1e300)
    program = tmp_path / "values.mojo"
    program.write_text(
        f"from std.math import *\nfrom std.memory import *\n\n{body}\n\ndef main():\n"
        + "".join(f"    print({name}(Float64({value!r})))\n" for value in values)
    )
    result = subprocess.run(
        ["mojo", "run", str(program)], capture_output=True, text=True, timeout=300
    )
    expected = [math.copysign(math.floor(abs(v) + 0.5), v) for v in (2.5, -2.5)]
    assert [float(line) for line in result.stdout.split()] == [
        *expected,
        0.0,
        1e300,
    ], result.stderr
