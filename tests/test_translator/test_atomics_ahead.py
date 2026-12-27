"""Atomic operations whose result an index, an argument or a loop uses.

GLSL and Metal return the value the memory held anywhere in an expression, while HLSL and Slang store it with a
statement of its own.
"""

import pytest

from tests.test_translator.test_memory_views import _results, _translate

METAL = """#include <metal_stdlib>
using namespace metal;
#define add(place) atomic_fetch_add_explicit(place, 1u, memory_order_relaxed)
kernel void run(device atomic_uint* count [[buffer(0)]], device uint* items [[buffer(1)]],
                uint3 id [[thread_position_in_grid]]) {
    threadgroup atomic_uint kept[2];
    atomic_store_explicit(&kept[0], 2u, memory_order_relaxed);
    atomic_store_explicit(&kept[1], 0u, memory_order_relaxed);
    BODY
}
"""
# Name -> (body, the count at the end, the items at the end). The count starts at 1 and the items at 10, 11, ...
BODIES = {
    "index": ("items[add(count)] = 7;", 2, [10, 7, 12, 13, 14, 15]),
    "compound": ("items[add(count)] += 7;", 2, [10, 18, 12, 13, 14, 15]),
    "step": ("items[add(count)]++;", 2, [10, 12, 12, 13, 14, 15]),
    "index-read": ("items[0] = items[add(count)];", 2, [11, 11, 12, 13, 14, 15]),
    "argument": ("items[0] = max(5u, add(count));", 2, [5, 11, 12, 13, 14, 15]),
    "nested": ("items[items[add(count)] - 9] = 3;", 2, [10, 11, 3, 13, 14, 15]),
    "threadgroup": ("items[add(&kept[0])] = 7;", 1, [10, 11, 7, 13, 14, 15]),
    "pointer": (
        "device uint* place = items + add(count); place[0] = 3; place[1] = 4;",
        2,
        [10, 3, 4, 13, 14, 15],
    ),
    "for-start": (
        "for (uint k = add(&kept[0]); k < 4; k++) { items[k] = k; }",
        1,
        [10, 11, 2, 3, 14, 15],
    ),
    "for-condition": (
        "for (uint k = 0; add(count) < 4; k++) { if (k == 1) { continue; } items[k] = k; }",
        5,
        [0, 11, 2, 13, 14, 15],
    ),
    "for-step": (
        "for (uint k = 0; k < 4; k = add(count) + 2) { items[k] = 9; }",
        3,
        [9, 11, 12, 9, 14, 15],
    ),
    "while": ("while (add(&kept[1]) < 3) { items[0]++; }", 1, [13, 11, 12, 13, 14, 15]),
    "do": (
        "do { items[0]++; } while (add(&kept[1]) < 3);",
        1,
        [14, 11, 12, 13, 14, 15],
    ),
    "else-if": (
        "if (max(0u, add(count)) == 5) { items[0] = 1; } else if (max(0u, add(count)) == 2) { items[0] = 2; }",
        3,
        [2, 11, 12, 13, 14, 15],
    ),
    "and": (
        """bool a = id.x > 2 && add(count) > 0; bool b = id.x < 2 && add(count) == 1;
        items[0] = a; items[1] = b;""",
        2,
        [0, 1, 12, 13, 14, 15],
    ),
    "or": (
        "if (id.x < 2 || add(count) > 0) { items[0] = 1; } if (id.x > 2 || add(count) > 1) { items[1] = 1; }",
        2,
        [1, 11, 12, 13, 14, 15],
    ),
    "choice": (
        "items[0] = id.x > 2 ? add(count) : 4u; items[1] = 1 + (id.x < 2 ? add(count) : 4u);",
        2,
        [4, 2, 12, 13, 14, 15],
    ),
    "choice-in-index": (
        "items[id.x < 2 ? add(count) : 4u] = 1; items[id.x > 2 ? add(count) : 4u] = 2;",
        2,
        [10, 1, 12, 13, 2, 15],
    ),
    "nested-choice": (
        """items[0] = max(1u, id.x > 2 ? add(count) : (id.y > 2 && add(count) > 0) ? add(count) : add(count) + 5);""",
        2,
        [6, 11, 12, 13, 14, 15],
    ),
    "while-and": (
        "uint k = 0; while (k < 2 && add(count) < 9) { items[k++] = 1; } items[2] = k;",
        3,
        [1, 1, 2, 13, 14, 15],
    ),
    "do-and": (
        "uint k = 0; do { items[k++] = 1; } while (k < 2 && add(count) < 9);",
        2,
        [1, 1, 12, 13, 14, 15],
    ),
}


@pytest.mark.parametrize("name", BODIES)
@pytest.mark.parametrize("target", ["directx", "slang", "vulkan"])
def test_the_result_is_read_once(tmp_path, target, name):
    body, count, items = BODIES[name]
    buffers = [[1], [10, 11, 12, 13, 14, 15]]
    source = METAL.replace("BODY", body)
    assert _results(tmp_path, target, source, ".metal", buffers) == [[count], items]


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_an_atomic_in_front_of_its_statement(tmp_path, target):
    source = METAL.replace("BODY", "items[add(count)] = 7;")
    code = " ".join(_translate(tmp_path, source, target, ".metal").split())
    call = "InterlockedAdd(count[0], 1u,"
    assert code.index(call) < code.index("] = 7;")


GLSL = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Count { uint count; };
layout(std430, binding = 1) buffer Items { uint items[]; };
shared uint kept;
void main() {
    uint x = gl_GlobalInvocationID.x;
    kept = 0u;
    if (x > 2u && atomicAdd(count, 1u) > 0u) { items[0] = 1u; }
    items[1] = x < 2u || atomicExchange(count, 9u) > 0u ? 5u : 6u;
    items[x < 2u ? atomicAdd(kept, 2u) + 2u : 3u] = 7u;
    items[4] = kept;
    items[atomicMax(count, 3u) + 4u] = 8u;
}
"""


@pytest.mark.parametrize("target", ["directx", "slang", "vulkan", "wgsl"])
def test_an_atomic_on_a_block_runs_under_its_condition(tmp_path, target):
    buffers = [[1], [10, 11, 12, 13, 14, 15]]
    count, items = _results(tmp_path, target, GLSL, ".comp", buffers)
    assert (count, items) == ([3], [10, 5, 7, 13, 2, 8])
