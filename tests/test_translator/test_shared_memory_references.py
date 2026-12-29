"""Threadgroup memory that a Metal helper takes by reference stays the memory that all threads share.

An ``inout`` parameter of HLSL and GLSL is a copy: each thread would write the whole array back over the values of the
others. DXC's SPIR-V passes the memory itself and hides the copies that its DXIL makes, so the tests look at the
parameters as well as at the values.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.directx_values import DirectXWorkgroupPointerError
from crosstl.translator.semantics import memory_pointers
from tests.kernel_value_helpers import VALUE_TARGETS, run_code
from tools.coverage import validators

READ = """
struct Pair { float value; int count; };
float next(threadgroup float mem[8], uint tid) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return mem[(tid + 1) % 8];
}
float sum(threadgroup float (&mem)[8]) { float s = 0; for (int i = 0; i < 8; i++) { s += mem[i]; } return s; }
float value(threadgroup Pair& pair) { return pair.value; }
kernel void go(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float mem[8];
  threadgroup Pair pairs[8];
  mem[tid] = src[tid];
  pairs[tid].value = src[tid];
  float after = next(mem, tid);
  dst[tid] = after + 100 * sum(mem) + value(pairs[(tid + 1) % n]) / 8;
}
"""
# Written like candle's reductions: a threadgroup array for each size, all of one name.
BLOCKS = """
template <typename T, ushort N> struct Reducer {
  threadgroup T* mem;
  Reducer(threadgroup T mem[N]) { this->mem = mem; }
  T operator()(T value, uint tid) {
    mem[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = N / 2; s >= 1; s >>= 1) {
      if (tid < s) { mem[tid] = mem[tid] + mem[tid + s]; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return mem[0];
  }
};
template <typename T, ushort N>
void reduce(device const T* src, device T* dst, threadgroup T mem[N], uint tid) {
  Reducer<T, N> reducer(mem);
  dst[tid] = reducer(src[tid], tid);
}
kernel void go(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  switch (n) {
  case 16: { threadgroup float mem[16]; reduce<float, 16>(src, dst, mem, tid); break; }
  case 8: { threadgroup float mem[8]; reduce<float, 8>(src, dst, mem, tid); break; }
  }
}
"""
SAME_SIZE = """
void fill(threadgroup float mem[8], uint tid, float value) { mem[tid] = value; }
kernel void go(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
               constant uint& n [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  { threadgroup float mem[8]; fill(mem, tid, src[tid]); threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[tid] = mem[tid ^ 1]; }
  { threadgroup float mem[8]; fill(mem, tid, n); threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[tid] += 10 * mem[tid ^ 1]; }
}
"""
MOVED = """
void advance(device float* thread& p, float v) { *p = v; p += 1; }
struct Slot {
  threadgroup float* mem;
  Slot(threadgroup float* m) { this->mem = m; }
  void put(uint i) { mem[i] = i; }
};
kernel void go(device float* dst [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float mem[8];
  Slot slot(mem);
  slot.put(tid);
  device float* w = dst + 4;
  advance(w, 1.0f);
  advance(w, 2.0f);
}
"""
SOURCES = {
    "read": (READ, [i % 8 + 1 + 3600 + (i % 8 + 1) / 8 for i in range(1, 9)]),
    "blocks": (BLOCKS, [36.0] * 8),
    "same size": (SAME_SIZE, [(i ^ 1) + 1 + 80 for i in range(8)]),
}
THREADS = 8


def _translate(tmp_path, source, target):
    path = tmp_path / "shared.metal"
    path.write_text(f"#include <metal_stdlib>\nusing namespace metal;\n{source}")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_helpers_use_the_shared_memory(tmp_path, target, name):
    source, expected = SOURCES[name]
    code = _translate(tmp_path, source, target)
    assert not re.search(r"\binout\s+\w+\s+\w*(mem|pair)", code)
    if target == "directx":
        sizes = zip("XYZ", (THREADS, 1, 1))
        code = (
            "".join(f"#define CROSSGL_WORKGROUP_SIZE_{a} {n}\n" for a, n in sizes)
            + code
        )
    else:
        assert code.count("local_size_x = 1,") == 1
        code = code.replace("local_size_x = 1,", f"local_size_x = {THREADS},")
    buffers = [("f", range(1, 9)), ("f", [0] * 8), ("I", [THREADS])]
    _, values, _ = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1)
    assert list(values) == expected


@pytest.mark.parametrize("name", SOURCES)
def test_opencl_passes_the_array_as_a_local_pointer(tmp_path, name):
    code = _translate(tmp_path, SOURCES[name][0], "opencl")
    assert re.search(r"__local float\* \w*mem", code)
    if validators.available("opencl"):
        assert validators.validate("opencl", code).accepted


def test_opencl_passes_the_address_of_a_pointer_that_a_helper_moves(tmp_path):
    code = _translate(tmp_path, MOVED, "opencl")
    assert "advance(&w, 1.0f);" in code and "advance(&w, 2.0f);" in code
    assert re.search(r"put\(&\w*slot_mem, tid\)", code)
    if validators.available("opencl"):
        assert validators.validate("opencl", code).accepted


def test_hlsl_refuses_a_copy_of_shared_memory(tmp_path, monkeypatch):
    # Nothing that Metal can write is known to need this, so the lowering is switched off.
    monkeypatch.setattr(memory_pointers, "lowered_program", lambda *_: None)
    with pytest.raises(DirectXWorkgroupPointerError, match=r"'next\.mem"):
        _translate(tmp_path, READ, "directx")
