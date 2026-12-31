"""``++`` and ``--`` of Metal structures, and their unary operators."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Count {
    float a;
    Count operator++(int) thread { Count old = *this; a += 1; return old; }
    thread Count& operator++() thread { a += 1; return *this; }
    thread Count& operator--() thread { a -= 1; return *this; }
    Count operator--(int) thread { Count old = *this; a -= 2; return old; }
    Count operator~() const { return Count{a * 10}; }
    bool operator!() const { return a == 0; }
    Count operator+() const { return Count{a + 100}; }
};
struct Free { float a; };
thread Free& operator++(thread Free& v) { v.a += 1; return v; }
Free operator++(thread Free& v, int) { Free old = v; v.a += 3; return old; }
Free operator-(Free v) { return Free{-v.a}; }
struct Squares {
    int i;
    int operator*() const { return i * i; }
    thread Squares& operator++() thread { ++i; return *this; }
    bool operator!=(Squares other) const { return i != other.i; }
};
struct Holder { Count counts[2]; };

kernel void steps(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    Count y{in[1]};
    BODY
}
"""
CASES = {
    "before": (
        "++y; out[0] = y.a; Count z = ++y; out[1] = z.a; --y; out[2] = y.a;",
        [3, 4, 3],
    ),
    "after": (
        "y++; out[0] = y.a; Count z = y++; out[1] = z.a; out[2] = y.a; out[3] = (y--).a; out[4] = y.a;",
        [3, 3, 4, 4, 2],
    ),
    "unary": (
        "out[0] = (~y).a; out[1] = !y ? 1 : 0; Count w = +y; out[2] = w.a; out[3] = (~+y).a;",
        [20, 0, 102, 1020],
    ),
    "free": (
        "Free f{in[1]}; ++f; out[0] = f.a; Free old = f++; out[1] = old.a; out[2] = f.a; out[3] = (-f).a;",
        [3, 3, 6, -6],
    ),
    "iterator": (
        "float sum = 0; Squares end{4}; for (Squares it{1}; it != end; ++it) { sum += *it; } out[0] = sum;",
        [14],
    ),
    "loop": (
        "float sum = 0; for (Count c{0}; c.a < 4; c++) { sum += c.a; } out[0] = sum;",
        [6],
    ),
    "member": (
        "Holder h{{y, y}}; int i = int(in[0]); ++h.counts[i]; h.counts[0]--; out[0] = h.counts[0].a; "
        "out[1] = h.counts[1].a;",
        [0, 3],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_steps_call_the_operators(tmp_path, target, case):
    body, wanted = CASES[case]
    buffers = [("f", [0.0] * 5), ("f", [1.0, 2.0])]
    source = SOURCE.replace("BODY", body)
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[: len(wanted)] == wanted
