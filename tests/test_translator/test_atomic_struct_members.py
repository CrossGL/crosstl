"""Atomic loads and stores of structure members read through a pointer, and uniforms of 8 and 16 bits."""

from __future__ import annotations

import pytest

from tests.test_translator.test_memory_views import _results

ATOMICS = """#include <metal_stdlib>
using namespace metal;
struct Seeds { atomic_uint seed[2]; };
static uint second(device Seeds* s) { return atomic_load_explicit(&s->seed[1], memory_order_relaxed); }
kernel void run(device Seeds* s [[buffer(0)]]) {
  uint first = atomic_load_explicit(&s->seed[0], memory_order_relaxed);
  atomic_store_explicit(&s->seed[0], first + second(s), memory_order_relaxed);
}
"""

NARROW = """#include <metal_stdlib>
using namespace metal;
kernel void run(device int* o [[buffer(0)]], constant char& a [[buffer(1)]], constant ushort3& b [[buffer(2)]]) {
  o[0] = a * 2;
  o[1] = b.y + b.z;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang", "opengl"])
def test_atomic_operations_on_a_member_behind_a_pointer(tmp_path, target):
    (words,) = _results(tmp_path, target, ATOMICS, ".metal", [[5, 7]])
    assert words == [12, 7]


def test_a_narrow_uniform_has_the_bytes_of_metal_in_wgsl(tmp_path):
    words, *_ = _results(
        tmp_path,
        "wgsl",
        NARROW,
        ".metal",
        [[0, 0], [0xFD, 0, 0, 0], [1 | 600 << 16, 7, 0, 0]],
    )
    assert words == [0xFFFFFFFA, 607]
