"""The value an atomic reads, stored in a place of another type or used as a truth value."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

PLACES = """
#include <metal_stdlib>
using namespace metal;
struct Item { int plain; atomic_uint hits; };
static float half_of(float x) { return x * 0.5f; }
static float seen(device atomic_uint* c) { return atomic_load_explicit(c, memory_order_relaxed); }
kernel void k(device float* out [[buffer(0)]], device atomic_uint* c [[buffer(1)]],
              device atomic_int* s [[buffer(2)]], device Item* items [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
  out[0] = half_of(atomic_fetch_add_explicit(&c[i], 1u, memory_order_relaxed));
  out[1] = seen(c);
  out[2] = i == 0 ? atomic_fetch_add_explicit(&c[i], 1u, memory_order_relaxed) : 0.25f;
  int before = atomic_fetch_add_explicit(&c[i], 1u, memory_order_relaxed);
  out[3] = before - 20;
  uint last = atomic_exchange_explicit(&s[i], 4, memory_order_relaxed);
  out[4] = last > 5u;
  half small = atomic_load_explicit(&s[0], memory_order_relaxed);
  out[5] = small;
  float3 all = atomic_load_explicit(&c[0], memory_order_relaxed);
  out[6] = all.y;
  bool any = atomic_load_explicit(&c[0], memory_order_relaxed);
  out[7] = any;
  out[8] = atomic_load_explicit(&items[i].hits, memory_order_relaxed);
}
"""
WIDE = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], device atomic_int* s [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  long wide = atomic_load_explicit(&s[i], memory_order_relaxed);
  out[0] = wide - 10;
}
"""
OPERANDS = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], device atomic_uint* c [[buffer(1)]],
              device atomic_int* s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  int below = -1;
  out[0] = below < atomic_load_explicit(&c[i], memory_order_relaxed);
  out[1] = atomic_load_explicit(&c[i], memory_order_relaxed) / 2.0f;
  out[2] = atomic_load_explicit(&s[i], memory_order_relaxed) / 2u > 100u;
  out[3] = (atomic_load_explicit(&c[i], memory_order_relaxed) - 9) / 2 > 100;
  if (atomic_load_explicit(&c[i], memory_order_relaxed)) out[4] = 1.0f;
  out[5] = !atomic_load_explicit(&c[i], memory_order_relaxed);
  int turns = 0;
  while (atomic_load_explicit(&c[i], memory_order_relaxed) && turns < 3) turns++;
  out[6] = turns;
  out[7] = atomic_load_explicit(&s[i], memory_order_relaxed) ? 10 : 20;
}
"""
GLSL = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Results { float o[]; };
layout(std430, binding = 1) buffer Counters { uint c; int s; uint more[]; };
shared uint group;
float half_of(float x) { return x * 0.5; }
void main() {
  o[0] = atomicAdd(c, 1u);
  float x = atomicMax(more[gl_GlobalInvocationID.x], 2u);
  o[1] = x;
  o[2] = half_of(atomicOr(s, 0));
  group = 4u;
  o[3] = atomicAdd(group, 3u);
  uint back = atomicMin(s, -9);
  o[4] = back > 5u ? 1.0 : 0.0;
  o[5] = vec2(atomicAdd(c, 1u), 1.0).x;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomic_results_convert_to_the_type_of_their_place(tmp_path, target):
    buffers = [("f", [0.0] * 9), ("I", [7]), ("i", [-3]), ("I", [1, 5])]
    out, counts, signed, _items = kernel_values(tmp_path, PLACES, target, buffers, 1)
    assert out == [3.5, 8, 8, -11, 1, 4, 10, 1, 5]
    assert (counts, signed) == ([10], [4])


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomic_results_widen(tmp_path, target):
    buffers = [("f", [0.0]), ("i", [-3])]
    assert kernel_values(tmp_path, WIDE, target, buffers, 1)[0] == [-13]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomic_results_are_operands_and_conditions(tmp_path, target):
    buffers = [("f", [0.0] * 8), ("I", [7]), ("i", [-3])]
    out = kernel_values(tmp_path, OPERANDS, target, buffers, 1)[0]
    assert out == [0, 3.5, 1, 1, 1, 0, 3, 10]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_glsl_atomic_results_convert_to_the_type_of_their_place(tmp_path, target):
    buffers = [("f", [0.0] * 6), ("I", [7, 2**32 - 3, 5])]
    out, counters = kernel_values(tmp_path, GLSL, target, buffers, 1, suffix=".comp")
    assert out == [7, 5, -1.5, 4, 1, 8]
    assert counters == [9, 2**32 - 9, 5]
