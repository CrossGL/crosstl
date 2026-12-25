"""Kernels whose storage pointers are chosen, viewed as other types or passed on, by the values they compute."""

import shutil

import pytest

import crosstl
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution

_HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
_FLOATS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
_INTS = [11, 22, 33, 44, 55, 66, 77, 88]

# Name -> (source, the buffers, what the last one holds after three invocations).
KERNELS = {
    # Issue 2054
    "a chosen pointer as an argument": (
        """
int read_value(const constant int* values) { return values[0]; }
int twice(const constant int* values, bool far) { return read_value(far ? values + 2 : values) * 2; }
kernel void run(const constant int* values [[buffer(0)]], device int* results [[buffer(1)]],
                uint tid [[thread_position_in_grid]]) {
  int calls = 0;
  device int* shifted = results + 1;
  shifted[tid] = read_value((tid == 0 ? values : tid == 1 ? values + 1 : values + 3) + tid);
  shifted[tid + 3] = twice(values + tid, tid == 1) + read_value((calls++ == 0) ? values : values + 1) + calls;
}""",
        [("i", _INTS), ("i", [0] * 8)],
        [0, 11, 33, 66, 34, 100, 78, 0],
    ),
    # Issue 2145
    "bytes and words as bytes": (
        """
uint read_byte(const device uchar* bytes, uint index) { return uint(bytes[index]); }
uint read_pair(const device uchar* bytes, uint index) { return read_byte(bytes + index, 0) * 1000 + read_byte(bytes, 0); }
kernel void run(const device uint* words [[buffer(0)]], device uint* output [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  output[i] = read_byte((const device uchar*)words + 1, i);
  output[i + 3] = read_pair((const device uchar*)words + i, 2);
}""",
        [("I", [0x2F1F1711, 0x08070605]), ("I", [0] * 7)],
        [23, 31, 47, 31017, 47023, 5031, 0],
    ),
    # Issue 2051
    "atomics through a structure's pointer": (
        """
struct Counter { atomic_int value; int spare; };
struct View { device Counter* counters; };
int add_value(thread const View& view, uint index, int value) {
  return atomic_fetch_add_explicit(&view.counters[index].value, value, memory_order_relaxed);
}
kernel void run(const device int* values [[buffer(0)]], device Counter* results [[buffer(1)]],
                uint index [[thread_position_in_grid]]) {
  View view{results}; View next{results + 1};
  add_value(view, 0, values[index]);
  results[index + 1].spare = add_value(next, index, 5);
}""",
        [("i", _INTS), ("i", [100, 1, 2, 3, 4, 5, 6, 7])],
        [166, 1, 7, 2, 9, 4, 11, 6],
    ),
    # Issue 4022
    "an over-aligned byte record over records": (
        """
struct Pair { float re; float im; };
struct Loader {
  threadgroup Pair* dst;
  const device Pair* src;
  struct alignas(sizeof(Pair)) ReadVector { uchar v[sizeof(Pair) * 2]; };
  Loader(threadgroup Pair* dst_, const device Pair* src_) : dst(dst_), src(src_) {}
};
void Loader__copy(const thread Loader& self, uint i, uint k) {
  *((threadgroup Loader::ReadVector*)(&self.dst[2 * k])) = *((const device Loader::ReadVector*)(&self.src[2 * i]));
}
kernel void run(const device Pair* src [[buffer(0)]], device Pair* out [[buffer(1)]],
                uint tid [[thread_position_in_grid]]) {
  threadgroup Pair tile[4];
  Loader loader(tile, src);
  Loader__copy(loader, tid, 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[2 * tid] = tile[3]; out[2 * tid + 1] = tile[2];
}""",
        [("f", _FLOATS), ("f", [0.0] * 12)],
        [3.0, 4.0, 1.0, 2.0, 7.0, 8.0, 5.0, 6.0, 11.0, 12.0, 9.0, 10.0],
    ),
    "scalars of workgroup records": (
        """
struct Pair { float re; float im; };
kernel void run(const device Pair* src [[buffer(0)]], device float* out [[buffer(1)]],
                uint tid [[thread_position_in_grid]]) {
  threadgroup Pair tile[2];
  tile[0] = src[tid]; tile[1] = src[tid + 3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const float* scalars = reinterpret_cast<threadgroup const float*>(tile);
  out[tid] = 10 * scalars[2 * (tid & 1) + 1] + scalars[tid + 1];
}""",
        [("f", _FLOATS), ("f", [0.0] * 4)],
        [22.0, 109.0, 72.0, 0.0],
    ),
}
_TARGETS = {
    "vulkan": None,
    "directx": "hlsl",
    "opengl": "glsl",
    "wgsl": "wgsl",
    "slang": "slang",
}


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("name", KERNELS)
def test_storage_pointers_reach_the_memory_they_reach_in_metal(tmp_path, name, target):
    source, buffers, expected = KERNELS[name]
    path = tmp_path / "kernel.metal"
    path.write_text(_HEAD + source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    compiled = _TARGETS[target]
    assembly = execution.as_spirv(compiled, code) if compiled else code
    assert _run(tmp_path, env, assembly, buffers, groups=3)[-1] == expected
