"""Workgroup-shared memory that a program declares outside its functions, and entry point built-ins, in Mojo output."""

import re

import crosstl
from tools.coverage import validators

GLSL = """#version 460
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer A { int a[]; };
layout(std430, binding = 1) buffer B { int o[]; };
struct P { int n; float w; };
shared P best;
shared vec4 sum;
shared uint bits;
shared int total;
shared int tile[2];
int cell(int tile) { return tile + 1; }
void put(int v) { atomicMax(best.n, v); atomicOr(bits, uint(v)); atomicAdd(total, v); tile[1] = v; }
int add(int x) { int total = x; { int bits = 2; total += bits; } return total + best.n; }
void main() {
  if (gl_LocalInvocationIndex == 0) { best.n = 0; best.w = 1.5; sum = vec4(0); bits = 0u; total = 0; }
  barrier();
  put(a[gl_LocalInvocationIndex]);
  barrier();
  sum.y = best.w;
  o[gl_LocalInvocationIndex] = add(1) + int(bits) + cell(2) + total + int(sum.y) + tile[1];
}
"""

HLSL = """RWStructuredBuffer<int> o : register(u0);
groupshared int cell;
groupshared float tile[2];
void stash(float x) { tile[0] = x; }
float take(float x) { stash(x); return tile[0]; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint index : SV_GroupIndex) {
    int before;
    InterlockedAdd(cell, 5, before);
    InterlockedCompareExchange(cell, 5, 6, before);
    o[id.x] = before + cell + int(take(2.0)) + index;
}
"""

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device uint* o [[buffer(0)]], uint li [[thread_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]],
                  uint group [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]],
                  uint3 size [[threads_per_threadgroup]], uint3 count [[threadgroups_per_grid]]) {
  o[li] = lane + width + group + groups + size.x + count.y;
}
"""


def _mojo(tmp_path, source, name):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    if not validators.missing("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log + code
    return code


def test_the_kernel_declares_the_shared_variables_of_the_module(tmp_path):
    code = _mojo(tmp_path, GLSL, "probe.comp")
    kernel = code[code.index("def compute_main(") :]
    for declaration in (
        "var best = stack_allocation[1, P,",
        "var bits = stack_allocation[1, UInt32,",
        "var total = stack_allocation[1, Int32,",
        "var tile = stack_allocation[2, Int32,",
    ):
        assert declaration in kernel
        assert code.count(declaration) == 1
    # A helper takes the ones it reads, and a local or a parameter of the same name hides one.
    put = re.search(r"def put\((.*)\) -> None:", code).group(1)
    assert re.findall(r"(\w+): UnsafePointer", put) == ["best", "bits", "total", "tile"]
    assert "def cell(tile: Int32) -> Int32:" in code
    assert "var total: Int32 = x" in code


def test_functions_outside_the_stages_take_shared_arrays(tmp_path):
    code = _mojo(tmp_path, HLSL, "probe.hlsl")
    assert re.search(r"def stash\(x: Float32, tile: UnsafePointer\[", code)
    assert "stash(x, tile)" in code
    assert re.search(r"var \w+: Int32 = Atomic\[Int32\]\.fetch_add\(.*cell\[0\]", code)


def test_the_kernel_computes_the_built_in_inputs_of_the_entry_point(tmp_path):
    code = _mojo(tmp_path, METAL, "probe.metal")
    kernel = code[code.index("def probe(") :]
    assert kernel.startswith("def probe(o: UnsafePointer[UInt32, MutAnyOrigin]) ->")
    assert "var subgroup_invocation_id: UInt32 = UInt32(lane_id())" in kernel
    assert "var lane: UInt16 = UInt16(subgroup_invocation_id)" in kernel
    assert "var width: UInt32 = UInt32(UInt32(WARP_SIZE))" in kernel
    assert "UInt32(block_dim.x)" in kernel and "UInt32(grid_dim.y)" in kernel
