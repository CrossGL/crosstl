"""The wave numbers of an HLSL kernel whose own arrays take all of Direct3D's group memory."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void number(__global float* out) {
    __local TYPE work[SIZE];
    uint i = get_local_id(0);
    work[i] = (TYPE)(get_sub_group_id() * 100 + get_sub_group_local_id());
    barrier(CLK_LOCAL_MEM_FENCE);
    out[i] = (float)work[63 - i];
}
"""


def source(kind, size):
    return SOURCE.replace("TYPE", kind).replace("SIZE", str(size))


@pytest.mark.parametrize(
    "target, kind, size",
    [
        ("directx", "float", 8192),
        ("directx", "int", 8192),
        ("directx", "ulong", 4096),
        ("vulkan", "float", 8192),
    ],
)
def test_a_kernel_that_declares_all_group_memory(tmp_path, target, kind, size):
    (out,) = kernel_values(
        tmp_path, source(kind, size), target, [("f", [0.0] * 64)], 1, ".cl"
    )
    lanes = 1 + int(max(out)) % 100
    assert out == [float(i // lanes * 100 + i % lanes) for i in reversed(range(64))]


@pytest.mark.parametrize("size, borrows", [(8192, True), (8161, True), (8160, False)])
def test_only_a_table_without_room_is_borrowed(tmp_path, size, borrows):
    path = tmp_path / "source.cl"
    path.write_text(source("float", size))
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    declared = re.findall(r"groupshared (\w+) \w+\[(\d+)\]", code)
    table = [] if borrows else [("uint", "32")]
    assert sorted(declared) == sorted([("float", str(size)), *table])
