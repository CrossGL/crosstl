"""Threadgroup arguments of several Metal kernels that share a name, in WGSL, which declares them at module scope."""

import crosstl
from tools.coverage import validators

KERNELS = """#include <metal_stdlib>
using namespace metal;
kernel void ka(device int* v [[buffer(0)]], threadgroup int* tile [[threadgroup(0)]],
               uint l [[thread_index_in_threadgroup]]) {
  tile[l] = v[l];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v[l] = tile[l ^ 1];
}
kernel void kb(device float* v [[buffer(0)]], threadgroup int8_t* tile [[threadgroup(0)]],
               uint l [[thread_index_in_threadgroup]]) {
  threadgroup float* values = (threadgroup float*)tile;
  values[l] = v[l];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v[l] = values[l ^ 1];
}
"""


def test_each_kernel_keeps_its_own_memory(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(KERNELS)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    declared = [line for line in code.splitlines() if "var<workgroup>" in line]
    assert len(declared) == 2 and len(set(declared)) == 2, code
    if validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log


def test_variables_named_like_address_spaces_get_other_names(tmp_path):
    path = tmp_path / "names.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
constant int function[2] = {1, 2};
constant int storage[2] = {3, 4};
kernel void k(device int* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  threadgroup int workgroup[2];
  workgroup[i & 1] = 1;
  x[i] = storage[i & 1] + function[i & 1] + workgroup[i & 1];
}
""")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "var<workgroup> workgroup_:" in code and "storage_" in code
    if validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log
