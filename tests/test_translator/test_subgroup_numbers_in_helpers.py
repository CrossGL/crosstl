"""Helpers that read the subgroup's number and the number of subgroups, which HLSL output computes in the entry point."""

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """uint tail(uint i) { return get_sub_group_id() * 100 + get_num_sub_groups() * i; }
uint twice(uint i) { return tail(i) + tail(i); }
__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void k(__global uint* o) {
    o[get_global_id(0)] = twice(3) + get_num_sub_groups(); }"""


def test_hlsl_helpers_take_them_as_arguments(tmp_path):
    path = tmp_path / "kernel.cl"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "uint tail(uint i, uint cgl_NumSubgroups_1, uint cgl_SubgroupID_1)" in code
    assert "tail(i, cgl_NumSubgroups_2, cgl_SubgroupID_2)" in code
    assert code.count("__crossgl_physical_subgroup_id(groupIndex)") == 1


def test_values(tmp_path):
    (out,) = kernel_values(tmp_path, SOURCE, "directx", [("I", [0, 0])], 2, ".cl")
    assert out == [7, 7]
