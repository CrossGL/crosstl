"""Stores to a part of a buffer element, through a pointer that a structure holds."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "slang")
PLACES = """
#include <metal_stdlib>
using namespace metal;
struct Inner { int n[3]; uint tail; };
struct Item { int values[4]; Inner inner[2]; int count; float4 v; };
struct Holder { device Item* items; };
static void mark(Holder h, uint k, uint j) {
  h.items[k].values[j] = 5;
  h.items[k].values[j + 1] += 6;
  h.items[k].inner[1].n[j] = 9;
  h.items[k].inner[j].tail = 8u;
  h.items[k].v[j] = 1.5f;
  h.items[k].v[3] += 2.5f;
  h.items[k].count++;
  STEPS
}
kernel void k(device Item* items [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Holder h;
  h.items = items;
  mark(h, i, i + 1);
  out[0] = h.items[i].values[1];
  out[1] = h.items[i].values[2];
  out[2] = h.items[i].inner[1].n[1];
  out[3] = h.items[i].inner[1].tail;
  out[4] = h.items[i].v.y;
  out[5] = h.items[i].v[3];
  out[6] = h.items[i].count;
  out[7] = h.items[i].inner[0].n[0];
  out[8] = h.items[i].inner[0].n[1];
}
"""
STEPS = """
  int before = h.items[k].count++;
  int after = ++h.items[k].count;
  h.items[k].inner[0].n[0] = before * 10 + after;
  h.items[k].inner[0].n[1]--;
"""
NARROW = """
#include <metal_stdlib>
using namespace metal;
struct Item { uchar level[4]; ushort bits; };
struct Holder { device Item* items; };
static void mark(Holder holder, uint k) {
  holder.items[k].level[1] |= 3;
  holder.items[k].level[3] -= 1;
  holder.items[k].bits += 5;
}
kernel void k(device Item* items [[buffer(0)]], device uint* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Holder holder;
  holder.items = items;
  mark(holder, i);
  holder.items[i].level[2]++;
  out[0] = holder.items[i].level[1];
  out[1] = holder.items[i].level[2];
  out[2] = holder.items[i].level[3];
  out[3] = holder.items[i].bits;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    ("steps", "results"),
    [("", [1, 0, 0]), (STEPS, [3, 13, -1])],
    ids=["stores", "steps"],
)
def test_stores_to_a_part_of_an_element_reach_the_buffer(
    tmp_path, target, steps, results
):
    buffers = [("I", [0] * 32), ("f", [0.0] * 9)]
    _items, out = kernel_values(
        tmp_path, PLACES.replace("STEPS", steps), target, buffers, 1
    )
    assert out == [5, 6, 9, 8, 1.5, 2.5, *results]


@pytest.mark.parametrize("target", TARGETS)
def test_updates_of_narrow_parts_wrap(tmp_path, target):
    buffers = [("I", [0] * 8), ("I", [0] * 4)]
    _items, out = kernel_values(tmp_path, NARROW, target, buffers, 1)
    assert out == [3, 1, 255, 5]
