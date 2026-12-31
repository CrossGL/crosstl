"""Atomic operations through a pointer that points into one of several buffers.

PyTorch's ``ScanKernel.metal`` reads ``atomic_load_explicit(&slot[i], ...)`` with ``slot = done ? inclusive :
aggregates``. A target whose pointers are indices has a number for the buffer, and a function that makes the atomic
operation on the buffer with that number.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

INTEGERS = """#include <metal_stdlib>
using namespace metal;
template <int VEC>
inline void walk(device atomic_uint* status, device atomic_uint* sums, device atomic_uint* done, uint look, thread uint* carry) {
    while (true) {
        uint st = atomic_load_explicit(&status[look], memory_order_relaxed);
        device atomic_uint* slot = (st == 2u) ? done : sums;
        for (int c = 0; c < VEC; c++) carry[c] += atomic_load_explicit(&slot[look * VEC + c], memory_order_relaxed);
        if (st == 2u || look == 0) return;
        look -= 1;
    }
}
kernel void run(device atomic_uint* status [[buffer(0)]], device atomic_uint* a [[buffer(1)]], device atomic_uint* b [[buffer(2)]], device uint* o [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint carry[2] = {0, 0};
    walk<2>(status, a, b, 2, carry);
    o[0] = carry[0]; o[1] = carry[1];
    for (uint k = 0; k < 2; k++) {
        device atomic_uint* p = k == 1 ? a + 1 : b;
        o[2 + k * 6] = atomic_fetch_add_explicit(p, 5, memory_order_relaxed);
        o[3 + k * 6] = atomic_fetch_max_explicit(p + 1, 25, memory_order_relaxed);
        o[4 + k * 6] = atomic_exchange_explicit(&p[2], 7, memory_order_relaxed);
        atomic_store_explicit(&p[3], 90 + k, memory_order_relaxed);
        uint expected = o[2 + k * 6] + 5;
        while (!atomic_compare_exchange_weak_explicit(p, &expected, 1000 + k, memory_order_relaxed, memory_order_relaxed) && expected < 1000) {}
        o[5 + k * 6] = expected;
        expected = 1;
        bool changed = atomic_compare_exchange_weak_explicit(p, &expected, 3, memory_order_relaxed, memory_order_relaxed);
        o[6 + k * 6] = expected + (changed ? 1 : 0);
        o[7 + k * 6] = atomic_fetch_sub_explicit(p + 1, 1, memory_order_relaxed);
    }
}
"""

NUMBERS = """#include <metal_stdlib>
using namespace metal;
kernel void run(device float* a [[buffer(0)]], device float* b [[buffer(1)]], device uint* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    for (uint k = 0; k < 2; k++) {
        device atomic_float* f = reinterpret_cast<device atomic_float*>(k == 1 ? a + 1 : b);
        o[k * 3] = uint(atomic_fetch_add_explicit(f, 1.5f, memory_order_relaxed) * 2);
        o[k * 3 + 1] = uint(atomic_exchange_explicit(f + 1, 9.5f, memory_order_relaxed) * 2);
        atomic_store_explicit(&f[2], atomic_load_explicit(f, memory_order_relaxed) + k, memory_order_relaxed);
        device atomic_int* n = reinterpret_cast<device atomic_int*>(k == 0 ? o + 6 : o + 7);
        o[k * 3 + 2] = uint(atomic_fetch_min_explicit(n, -int(k) - 1, memory_order_relaxed));
    }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomics_on_one_of_two_buffers(tmp_path, target):
    a, b = (10, 20, 30, 40, 50, 60), (1, 2, 3, 4, 5, 6)
    values = kernel_values(
        tmp_path,
        INTEGERS,
        target,
        [("I", (0, 2, 1)), ("I", a), ("I", b), ("I", (0,) * 14)],
        1,
    )

    out = [50 + 3, 60 + 4]
    out += [1, 2, 3, 6, 1000, 25]
    out += [20, 30, 40, 25, 1001, 30]
    assert values == [
        [0, 2, 1],
        [10, 1001, 29, 7, 91, 60],
        [1000, 24, 7, 90, 5, 6],
        out,
    ]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomics_on_numbers_in_one_of_two_buffers(tmp_path, target):
    values = kernel_values(
        tmp_path,
        NUMBERS,
        target,
        [
            ("f", (0.5, 1.5, 2.5, 3.5)),
            ("f", (10.5, 11.5, 12.5)),
            ("I", (0,) * 6 + (5, 7)),
        ],
        1,
    )

    assert values == [
        [0.5, 3.0, 9.5, 4.0],
        [12.0, 9.5, 12.0],
        [21, 23, 5, 3, 5, 7, 2**32 - 1, 2**32 - 2],
    ]


SIGNS = """#include <metal_stdlib>
using namespace metal;
kernel void run(device uint* u [[buffer(0)]], device int* s [[buffer(1)]], device int* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    device atomic_int* p = CHOSEN;
    o[0] = atomic_fetch_min_explicit(p, -4, memory_order_relaxed);
    o[1] = atomic_fetch_max_explicit(p, -2, memory_order_relaxed);
    o[2] = atomic_fetch_sub_explicit(p, 3, memory_order_relaxed);
    o[3] = atomic_fetch_or_explicit(p, 2, memory_order_relaxed);
    int expected = -5;
    while (!atomic_compare_exchange_weak_explicit(p, &expected, -9, memory_order_relaxed, memory_order_relaxed) && expected == -5) {}
    o[4] = expected;
    o[5] = atomic_load_explicit(p, memory_order_relaxed);
    device atomic_uint* q = OTHER;
    o[6] = int(atomic_fetch_max_explicit(q, 7u, memory_order_relaxed));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("chosen", [False, True])
def test_atomics_of_the_other_sign(tmp_path, target, chosen):
    places = (
        ("u + 1", "s + 1")
        if not chosen
        else ("o[7] == 1 ? u + 1 : u", "o[7] == 1 ? s + 1 : s")
    )
    source = SIGNS.replace("CHOSEN", f"(device atomic_int*)({places[0]})")
    source = source.replace("OTHER", f"(device atomic_uint*)({places[1]})")
    buffers = [("I", (3, 5)), ("i", (4, -6)), ("i", (0,) * 7 + (1,))]
    values = kernel_values(tmp_path, source, target, buffers, 1)

    assert values == [[3, 2**32 - 9], [4, -6], [5, -4, -2, -5, -5, -9, -6, 1]]


ROWS = """#include <metal_stdlib>
using namespace metal;
void count(device atomic_uint* left, device atomic_uint* right, uint selected) {
    device atomic_uint* rows[2];
    for (int i = 0; i < 2; ++i) rows[i] = (i == 0) ? left : right + 1;
    atomic_fetch_add_explicit(rows[selected] + 1, 3u + selected, memory_order_relaxed);
}
kernel void run(device atomic_uint* l [[buffer(0)]], device atomic_uint* r [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    count(l, r, i);
    count(r, l, i);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_atomics_on_an_array_of_buffers(tmp_path, target):
    buffers = [("I", (10, 20, 30)), ("I", (1, 2, 3))]
    values = kernel_values(tmp_path, ROWS, target, buffers, 2)

    assert values == [[10, 23, 34], [1, 5, 7]]
