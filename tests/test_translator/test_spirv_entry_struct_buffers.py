"""An entry parameter ``var<storage> p: array<S>`` is one SPIR-V buffer of structures.

SPIR-V output read it like GLSL's ``buffer S { ... } p[]``, an array of blocks: ``p[i]`` chose a descriptor and not an
element, so every HIP kernel with a pointer to a structure read and wrote other buffers than the one it was given.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import validators

HIP = """
struct P { int count; int scale[3]; };
extern "C" __global__ void k(int *out, P *params, const P *other) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = params[i].count + other[i + 1].scale[2];
    params[i + 2].scale[1] = i + 5;
    P copy = params[i];
    copy.count = 9;
    params[i + 2].scale[2] = copy.count + copy.scale[0];
}
"""

CROSSGL = """
struct P { i32 count; array<i32, 3> scale; };
@compute
@workgroup_size(1)
fn k(
    @group(0) @binding(0) var<storage, read_write> out: array<i32>,
    @group(0) @binding(1) var<storage, read_write> params: %s
) {
    out[0] = params[1].count;
}
"""


def translate(tmp_path, source, extension):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="spirv", format_output=False)


@pytest.mark.parametrize("declared", ["array<P>", "array<P, 4>"])
def test_an_entry_buffer_of_structures_is_one_descriptor(tmp_path, declared):
    code = translate(tmp_path, CROSSGL % declared, "cgl")
    assert "RuntimeDescriptorArray" not in code
    # The block's one member is the array.
    assert re.search(r'OpMemberName %\w+ 0 "params"', code)
    if validators.available("spirv"):
        result = validators.validate("spirv", code, "compute")
        assert result.accepted, result.log


def test_a_hip_kernel_reads_and_writes_the_elements(tmp_path):
    code = translate(tmp_path, HIP, "hip")
    if not validators.command("spirv-as"):
        pytest.skip("spirv-as is not installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(code, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    out, params, other = run_compute(
        tmp_path,
        binary,
        [("i", [0, 0]), ("i", list(range(16))), ("i", list(range(100, 112)))],
    )
    assert out == [0 + 107, 4 + 111]
    assert params == [*range(10), 5, 9 + 1, 12, 13, 6, 9 + 5]
    assert other == list(range(100, 112))
