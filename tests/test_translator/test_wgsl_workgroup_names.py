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
