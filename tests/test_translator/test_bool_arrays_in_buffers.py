"""Whole arrays of ``bool`` in buffers and constant blocks, where a target stores each element as a number."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("vulkan", "wgsl", "opengl", "slang", "directx")

COPIES = """#version 450
layout(local_size_x = 1) in;
struct S { bool f[2]; int n; };
layout(std140, binding = 0) uniform U { bool u[3]; bvec2 v[2]; S s; };
layout(std430, binding = 1) buffer B {
    bool b[3]; bool c[3]; S t; S list[2]; uint o[12];
};
uint bits(bool m[3]) { return uint(m[0]) + 2 * uint(m[1]) + 4 * uint(m[2]); }
uint pair(bool m[2]) { return uint(m[0]) + 2 * uint(m[1]); }
void main() {
    bool m[3] = u;
    o[0] = bits(m);
    o[1] = bits(u);
    o[2] = bits(b);
    b = m;
    o[3] = bits(b);
    c = u;
    bvec2 w[2] = v;
    o[4] = uint(w[1].y);
    t = s;
    bool g[2] = t.f;
    o[5] = pair(g);
    list[1].f = g;
    S q = list[1];
    o[6] = pair(q.f);
    q.f = bool[2](true, false);
    list[0] = q;
    o[7] = m[1] == b[1] ? 1 : 2;
}
"""

CALLS = """#version 450
layout(local_size_x = 1) in;
struct S { bool f[2]; int n; };
layout(std430, binding = 0) buffer B {
    bool b[3]; S list[2]; bool grid[2][2]; uint o[7];
};
uint bits(bool m[3]) { return uint(m[0]) + 2 * uint(m[1]) + 4 * uint(m[2]); }
uint pair(bool m[2]) { return uint(m[0]) + 2 * uint(m[1]); }
bool[3] make(bool x) { return bool[3](x, !x, true); }
void flip(inout bool m[3]) { for (int i = 0; i < 3; i++) m[i] = !m[i]; }
void turn(inout bool m) { m = !m; }
S build(bool m[2], int n) { return S(m, n); }
void main() {
    b = make(b[0]);
    o[0] = bits(b);
    flip(b);
    o[1] = bits(b);
    turn(b[1]);
    turn(list[1].f[0]);
    o[2] = bits(b) + 8 * pair(list[1].f);
    int i = 0;
    list[i] = build(grid[1], 4);
    i++;
    o[3] = pair(list[0].f) + uint(list[0].n + i);
    grid[0] = grid[1];
    o[4] = pair(grid[0]);
    list[1] = S(grid[0], 7);
    o[5] = pair(list[1].f) + 8 * uint(list[1].n);
    grid = bool[2][2](bool[2](true, false), bool[2](true, true));
    o[6] = pair(grid[0]) + 8 * pair(grid[1]);
}
"""

HLSL = """
struct S { bool f[2]; int n; };
cbuffer U : register(b0) { bool u[3]; bool2 v[2]; bool m[2][2]; S s; };
RWStructuredBuffer<uint> o : register(u1);
uint bits(bool m[3]) { return uint(m[0]) + 2 * uint(m[1]) + 4 * uint(m[2]); }
[numthreads(1, 1, 1)]
void main() {
    bool a[3] = u;
    bool2 w[2] = v;
    bool g[2][2] = m;
    bool h[2] = s.f;
    S q = s;
    o[0] = bits(a);
    o[1] = bits(u);
    o[2] = uint(w[0].x) + 2 * uint(w[0].y) + 4 * uint(w[1].x) + 8 * uint(w[1].y);
    o[3] = uint(g[0][0]) + 2 * uint(g[0][1]) + 4 * uint(g[1][0]) + 8 * uint(g[1][1]);
    o[4] = uint(h[0]) + 2 * uint(h[1]) + 4 * uint(q.f[1]);
    o[5] = q.n;
}
"""


def _registers(*rows):
    """A constant block with the values of each of ``rows`` at the start of a register."""
    return [word for row in rows for word in [*row, 0, 0, 0, 0][:4]]


# Mesa refuses the SPIR-V that glslang writes for ``t = s``, a copy between two layouts.
@pytest.mark.parametrize("target", [name for name in TARGETS if name != "opengl"])
def test_copies(tmp_path, target):
    block = _registers([1], [0], [1], [1, 0], [0, 1], [1], [1], [9])
    stored = [0, 1, 0] + [0, 0, 0] + [0, 0, 0] + [0, 0, 5] * 2 + [0] * 12
    buffers = [("I", block), ("I", stored)]
    result = kernel_values(
        tmp_path, COPIES, target, buffers, 1, ".comp", dx_layout=target == "directx"
    )[1]
    assert [bool(word) for word in result[:8]] == [1, 0, 1, 1, 0, 1, 1, 1]
    # ``t``, then the two elements of ``list``.
    assert result[8:15] == [9, 1, 0, 5, 1, 1, 5]
    assert result[15:23] == [5, 5, 2, 5, 1, 3, 3, 1]


# HLSL output cannot pass or store a whole array of a block yet.
@pytest.mark.parametrize("target", [name for name in TARGETS if name != "directx"])
def test_values_of_calls(tmp_path, target):
    stored = [1, 0, 0] + [0, 0, 3] + [0, 1, 3] + [0, 0, 0, 1] + [0] * 7
    result = kernel_values(tmp_path, CALLS, target, [("I", stored)], 1, ".comp")[0]
    #  make: 1 0 1; flip: 0 1 0; then ``b[1]`` and ``list[1].f[0]`` turn.
    want = [5, 2, 0 + 8 * 3, 2 + 5, 2, 2 + 56, 1 + 8 * 3]
    assert result[13:] == want
    assert result[:13] == [0, 0, 0, 0, 1, 4, 0, 1, 7, 1, 0, 1, 1]


CHOICE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B { bool a[2]; bool b[2]; int n; uint o; };
void main() {
    bool c[2] = n > 0 ? a : b;
    o = uint(c[0]) + 2 * uint(c[1]);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "slang"])
@pytest.mark.parametrize("n, want", [(1, 1), (0, 2)])
def test_a_chosen_array(tmp_path, target, n, want):
    buffers = [("I", [1, 0, 0, 1, n, 0])]
    result = kernel_values(tmp_path, CHOICE, target, buffers, 1, suffix=".comp")[0]
    assert result == [1, 0, 0, 1, n, want]


@pytest.mark.parametrize("target", TARGETS)
def test_constant_buffers_of_hlsl(tmp_path, target):
    # Each element of an array starts a register. ``n`` follows the last element of ``f``.
    block = _registers([1], [0], [1], [1, 0], [1, 1], [0], [1], [1], [0], [0], [1, 6])
    buffers = [("I", block), ("I", [0] * 6)]
    result = kernel_values(
        tmp_path, HLSL, target, buffers, 1, ".hlsl", dx_layout=target == "directx"
    )[1]
    assert result == [5, 5, 13, 6, 2 + 4, 6]


def test_rust_accepts_the_copies(tmp_path):
    path = tmp_path / "copies.comp"
    path.write_text(COPIES)
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    if not validators.available("rust"):
        pytest.skip("no compiler for Rust")
    result = validators.validate("rust", code, "compute")
    assert result.accepted, result.log
