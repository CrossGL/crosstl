"""Loops from a first to a last pointer: the pointers are compared, not the values they point at."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

VALUES = [7, 1, 4, 2, 8, 6]


def _digits(values):
    """``VALUES`` as the kernels below read them."""
    total = 0
    for value in values:
        total = total * 10 + value
    return total


# ``MEMORY`` is what declares an array, and ``SPACE`` the address space of a pointer into it.
FUNCTIONS = """
INLINE uint digits(SPACE uint* first, SPACE uint* last) {
    uint v = 0u;
    while (first != last) { v = v * 10u + *first; ++first; }
    return v;
}
INLINE uint both(SPACE uint* first, SPACE uint* last) { return digits(first, last) + 1u; }
INLINE uint length(SPACE uint* first, SPACE uint* last) { return (uint)(last - first); }
INLINE uint find(SPACE uint* first, SPACE uint* last, uint x) {
    SPACE uint* start = first;
    for (; first < last; ++first) { if (*first == x) { break; } }
    return (uint)(first - start);
}
"""
LOOPS = """
    MEMORY uint g[6]; MEMORY uint h[2][3];
    for (uint i = 0u; i < 6u; i++) { g[i] = n[i]; h[i / 3u][i % 3u] = n[i]; }
    uint v = 0u;
    for (SPACE uint* p = &g[0]; p != &g[0] + 6; ++p) { v = v * 10u + *p; }
    o[0] = v; v = 0u;
    for (SPACE uint* p = &g[1]; p < 3 + &g[1]; p++) { v = v * 10u + *p; }
    o[1] = v; v = 0u;
    SPACE uint* low = &g[0]; SPACE uint* high = &g[5];
    while (low < high) { uint t = *low; *low++ = *high; *high-- = t; }
    o[2] = g[0] * 100u + g[4]; o[3] = low >= high ? 1u : 0u; o[4] = &g[2] == low ? 1u : 0u;
    o[5] = (uint)(&g[4] - &g[1]);
"""
ROWS = """
    MEMORY uint h[2][3];
    for (uint i = 0u; i < 6u; i++) { h[i / 3u][i % 3u] = n[i]; }
    uint v = 0u; uint r = n[1];
    for (SPACE uint* p = h[1]; p != h[1] + 3; ++p) { v = v * 10u + *p; }
    o[0] = v; v = 0u;
    for (SPACE uint* p = &h[r][0]; p != &h[r][3]; ++p) { v = v * 10u + *p; }
    o[1] = v; v = 0u;
    for (SPACE uint* p = &h[0][0]; p != &h[0][0] + 6; ++p) { v = v * 10u + *p; }
    o[2] = v;
    o[3] = digits(h[1], h[1] + 3); o[4] = both(&h[0][0], &h[1][0]);
    o[5] = length(h[r], h[r] + 3) + find(h[1], h[1] + 3, 8u) * 10u;
"""
BUFFERS = """
    o[0] = digits(n, n + 6); o[1] = digits(&n[1], &n[5]); o[2] = both(n + 3, n + 6);
    o[3] = length(n + 1, n + 6); o[4] = find(n, n + 6, 2u);
    uint v = 0u;
    for (SPACE uint* p = &n[5]; p >= n + 2; --p) { v = v * 10u + *p; }
    o[5] = v;
"""
EXPECTED = {
    "loops": [_digits(VALUES), _digits(VALUES[1:4]), 601, 1, 0, 3],
    "rows": [286, 286, _digits(VALUES), 286, 715, 13],
    "buffers": [_digits(VALUES), _digits(VALUES[1:5]), 287, 5, 3, 6824],
}
MEMORIES = {
    ".metal": {"group": ("threadgroup", "threadgroup"), "own": ("", "thread")},
    ".cu": {"group": ("__shared__", ""), "own": ("", "")},
    ".cl": {"group": ("__local", "__local"), "own": ("", "")},
}
BUFFER_SPACE = {".metal": "device", ".cu": "", ".cl": "__global"}
KERNELS = {
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n",
        "kernel void k(device uint* o [[buffer(0)]], device uint* n [[buffer(1)]])",
    ),
    ".cu": ("", "__global__ void k(uint* o, uint* n)"),
    ".cl": (
        "",
        "__kernel __attribute__((reqd_work_group_size(1, 1, 1))) void k(__global uint* o, __global uint* n)",
    ),
}


def _program(suffix, body, functions, memory, space):
    head, kernel = KERNELS[suffix]
    text = f"{head}{functions}{kernel} {{{body}}}\n"
    inline = "__device__ " if suffix == ".cu" else ""
    for name, spelling in (("INLINE ", inline), ("MEMORY", memory), ("SPACE", space)):
        text = text.replace(name, spelling)
    return text


def _run(tmp_path, source, suffix, target):
    options = (
        {} if suffix == ".cl" else {"source_options": {"threadgroup_size": [1, 1, 1]}}
    )
    buffers = [("I", [0] * 6), ("I", VALUES)]
    return kernel_values(tmp_path, source, target, buffers, 1, suffix, **options)[0]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("memory", ["group", "own"])
@pytest.mark.parametrize("suffix", sorted(KERNELS))
def test_loops_over_arrays_end_at_their_last_pointer(tmp_path, suffix, memory, target):
    source = _program(suffix, LOOPS, "", *MEMORIES[suffix][memory])
    assert _run(tmp_path, source, suffix, target) == EXPECTED["loops"]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("memory", ["group", "own"])
@pytest.mark.parametrize("suffix", sorted(KERNELS))
def test_pointers_to_rows_are_compared(tmp_path, suffix, memory, target):
    source = _program(suffix, ROWS, FUNCTIONS, *MEMORIES[suffix][memory])
    assert _run(tmp_path, source, suffix, target) == EXPECTED["rows"]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("suffix", sorted(KERNELS))
def test_pointers_into_buffers_are_compared(tmp_path, suffix, target):
    source = _program(suffix, BUFFERS, FUNCTIONS, "", BUFFER_SPACE[suffix])
    assert _run(tmp_path, source, suffix, target) == EXPECTED["buffers"]
