"""Metal objects whose ``operator()`` hands out an element: ``matrix(row, column) = x``."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Grid {
    float v[6];
    thread float& operator()(int row, int column) thread { return v[row * 3 + column]; }
    float operator()(int row, int column) const { return v[row * 3 + column]; }
    float trace() thread { return (*this)(0, 0) + (*this)(1, 1); }
    void clear(int row) thread { for (int c = 0; c < 3; ++c) { (*this)(row, c) = 0; } }
};
struct Pair { Grid left; Grid right; };
struct Row {
    float v[3];
    thread float& at(int i) thread { return v[i]; }
    float at(int i) const { return v[i]; }
    float first() thread { return this->at(0) + at(1); }
    float last(Row other) const { return other.at(2); }
};
static float total(const thread Grid& g) {
    float sum = 0;
    for (int r = 0; r < 2; r++) { for (int c = 0; c < 3; c++) { sum += g(r, c); } }
    return sum;
}
static void scale(thread Grid& g, float by) { g(1, 2) *= by; g(0, 1) -= by; }
template <typename G> static float corner(thread G& g) { g(0, 2) = 40; return g(1, 0); }

kernel void run(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    Grid g{{1, 2, 3, 4, 5, 6}};
    int row = int(in[0]);
    BODY
}
"""
CASES = {
    "written": (
        "g(row, 0) = in[1] * 5; g(1, 1)++; float d = ++g(1, 1); out[0] = g(1, 0); out[1] = d; out[2] = g.v[4];",
        [10, 7, 7],
    ),
    "methods": (
        "out[0] = g.trace(); g.clear(0); out[1] = g.trace(); out[2] = g(0, 2);",
        [6, 5, 0],
    ),
    "references": (
        "scale(g, 2); out[0] = g(1, 2); out[1] = total(g); out[2] = corner(g) + g(0, 2);",
        [12, 25, 44],
    ),
    "members": (
        "Pair p{g, g}; p.right(row, 1) = 100; p.left(0, row) = p.right(1, 1) + 1;"
        " out[0] = p.left.v[1]; out[1] = p.right.v[4]; out[2] = p.left(1, 1);",
        [101, 100, 5],
    ),
    "constant": (
        "const Grid h = g; g(0, 1) = 50; out[0] = h(0, 1) + h(row, 2); out[1] = g(0, 1);",
        [8, 50],
    ),
    "named": (
        "Row r{{1, 2, 3}}; const Row s = r; r.at(1) = 9; r.at(2) = 8;"
        " out[0] = s.at(1); out[1] = r.first(); out[2] = s.last(r); out[3] = s.at(0) + r.at(2);",
        [2, 10, 8, 9],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_calls_that_hand_out_an_element_read_and_write_it(tmp_path, target, case):
    body, wanted = CASES[case]
    written, _read = kernel_values(
        tmp_path,
        SOURCE.replace("BODY", body),
        target,
        [("f", [0.0] * 4), ("f", [1.0, 2.0])],
        1,
    )
    assert written[: len(wanted)] == wanted
