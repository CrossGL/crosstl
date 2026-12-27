"""Atomic operations on floats in targets that have them on integers only."""

import shutil
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tests.test_translator.test_slang_storage_instances import MEMBER_ATOMICS
from tools.coverage import execution

_IN = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
_METAL = """#include <metal_stdlib>
using namespace metal;
{declarations}
kernel void run(const device float* in [[buffer(0)]], device {element}* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {{
{body}
}}
"""

# Name -> (file name, source, what nine floats of zero become when three invocations run).
KERNELS = {
    "metal buffer": (
        "kernel.metal",
        _METAL.format(
            declarations="",
            element="atomic<float>",
            body="""  atomic_fetch_add_explicit(&out[0], in[i], memory_order_relaxed);
  atomic_fetch_sub_explicit(out + 1, in[i], memory_order_relaxed);
  atomic_store_explicit(&out[i + 2], in[i] * 10, memory_order_relaxed);
  float before = atomic_exchange_explicit(&out[i + 2], 5.0f, memory_order_relaxed);
  atomic_store_explicit(&out[i + 5], before + 1, memory_order_relaxed);""",
        ),
        [6.0, -6.0, 5.0, 5.0, 5.0, 11.0, 21.0, 31.0, 0.0],
    ),
    "metal compare exchange": (
        "kernel.metal",
        _METAL.format(
            declarations="",
            element="atomic_float",
            body="""  float expected = atomic_load_explicit(&out[0], memory_order_relaxed);
  while (!atomic_compare_exchange_weak_explicit(&out[0], &expected, expected * 2 + 1,
                                                memory_order_relaxed, memory_order_relaxed)) {}
  atomic_fetch_add_explicit(&out[1 + i], in[i], memory_order_relaxed);""",
        ),
        [7.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
    "metal structure": (
        "kernel.metal",
        _METAL.format(
            declarations="""struct Bin { atomic<float> sum; float scale; atomic<float> twice; };
void add(device Bin* bins, uint k, float v) {
  atomic_fetch_add_explicit(&bins[k].sum, v, memory_order_relaxed);
  atomic_fetch_add_explicit(&bins[k].twice, 2 * v, memory_order_relaxed); }""",
            element="Bin",
            body="  add(out, 1, in[i]); out[i & 0].scale = 4;",
        ),
        [0.0, 4.0, 0.0, 6.0, 0.0, 12.0, 0.0, 0.0, 0.0],
    ),
    "metal view of words": (
        "kernel.metal",
        _METAL.format(
            declarations="""struct Pair { float real; float imag; };
void add_to(device atomic<float>* object, float val, uint offset) {
  atomic_fetch_add_explicit(&object[offset], val, memory_order_relaxed); }""",
            element="atomic<uint>",
            body="""  const device Pair* pairs = (const device Pair*)in;
  device atomic<float>* lanes = reinterpret_cast<device atomic<float>*>(out);
  add_to(lanes, pairs[i].real, 2 * (i & 1)); add_to(lanes, pairs[i].imag, 2 * (i & 1) + 1);""",
        ),
        [6.0, 8.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
    "metal view beside a structure of pointers": (
        "kernel.metal",
        _METAL.format(
            declarations="""struct Words { atomic<uint> val; };
struct Lanes { atomic<float> val; };
struct Inputs { const device float* values; };""",
            element="Words",
            body="""  Inputs inputs{in};
  device Lanes* lanes = reinterpret_cast<device Lanes*>(out);
  atomic_fetch_add_explicit(&(lanes[i & 1].val), inputs.values[i], memory_order_relaxed);""",
        ),
        [4.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
    "cuda": (
        "kernel.cu",
        """
__device__ float add(float* p, float v) { return atomicAdd(p, v); }
__global__ void run(const float* in, float* out) {
  int i = blockIdx.x;
  atomicAdd(&out[0], in[i]); add(out + 1, 2 * in[i]);
  atomicExch(&out[2 + i], in[i]);
}""",
        [6.0, 12.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0],
    ),
    "cuda shared memory": (
        "kernel.cu",
        """
__global__ void run(const float* in, float* out) {
  int i = blockIdx.x;
  __shared__ float sum[2]; __shared__ float one;
  if (threadIdx.x == 0) { sum[0] = 0; sum[1] = 1; one = 0; }
  __syncthreads();
  atomicAdd(&sum[threadIdx.x & 1], in[i]); atomicAdd(&one, in[i]);
  __syncthreads();
  out[i] = sum[0] + 10 * sum[1] + 100 * one;
}""",
        [111.0, 212.0, 313.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ),
}
_TARGETS = {
    "vulkan": None,
    "directx": "hlsl",
    "opengl": "glsl",
    "wgsl": "wgsl",
    "slang": "slang",
}


def _translate(tmp_path, name, target):
    file_name, source, _expected = KERNELS[name]
    path = tmp_path / file_name
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target, words", [("slang", "Buffer<uint>"), ("wgsl", "u32")])
def test_a_buffer_of_compared_floats_holds_words(tmp_path, target, words):
    assert words in _translate(tmp_path, "metal compare exchange", target)


def test_integer_atomics_keep_their_buffers(tmp_path):
    path = tmp_path / "kernel.metal"
    body = "  atomic_fetch_add_explicit(&out[0], int(in[i]), memory_order_relaxed);"
    path.write_text(_METAL.format(declarations="", element="atomic_int", body=body))
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "array<atomic<i32>>" in code and "cgl_atomic" not in code


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("name", KERNELS)
def test_float_atomics_lose_no_update(tmp_path, name, target):
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    code, compiled = _translate(tmp_path, name, target), _TARGETS[target]
    if "FloatBitwise" in code:
        pytest.skip("DXC has no SPIR-V form of InterlockedCompareExchangeFloatBitwise")
    assembly = execution.as_spirv(compiled, code) if compiled else code
    buffers = [("f", _IN), ("f", [0.0] * 9)]
    _read, written = _run(tmp_path, env, assembly, buffers, groups=3)
    assert written == KERNELS[name][2]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_slang_adds_to_a_float_member_of_a_structure(tmp_path):
    source = MEMBER_ATOMICS.replace(
        "atomicOr(bins[before].mask, 4u);", "atomicAdd(bins[before].weight, 1.5);"
    )
    # Three bins of an int, a uint and a float; the third counts from 1.
    bins = [0, 0, 0, 0, 0, _bits(2.25), 1, 7, _bits(0.5)]
    [after] = kernel_values(tmp_path, source, "slang", [("I", bins)], 1, ".cgl")
    assert after == [0, 0, 0, 0, 0, _bits(3.75), 2, 7, _bits(0.5)]
