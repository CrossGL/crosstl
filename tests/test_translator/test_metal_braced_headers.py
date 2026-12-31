"""Variables in the headers of Metal statements that take their value from braces or parentheses."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Pair { int a; int b; };
struct Mask { int bits; bool ok() const { return bits > 1; } };
constant int flags = 3;
struct Word { int f; int of() const { if (f & Mask{1}.bits) { return 5; } return 6; } };
int before(int x) { return x - 1; }

kernel void headers(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    int two = int(in[1]);
    float s = 0;
    BODY
    out[0] = s;
}
"""
CASES = {
    "for": (
        "for (int i{0}, j(4); i < j; ++i) { s += i + j; } for (uint i(1); i < 3; i++) { s += i; }",
        25,
    ),
    "structure": ("for (Pair p{1, 2}; p.a < 4; p.a++) { s += p.b; }", 6),
    "if": (
        "if (int n{before(two)}; n > 0) { s += n; } if (int m{before(two)}) { s += 10 * m; } "
        "if (Mask m{two}; m.ok()) { s += 100; } if (bool b{two > 5}) { s += b; } else if (int c{3}) { s += 1000 * c; }",
        3111,
    ),
    "while": ("int q{1}; while (int m{before(q)}) { q = 0; s += 100; } s += q;", 1),
    "switch": ("switch (int z{two}; z) { case 2: s += 7; break; default: break; }", 7),
    "expressions": (
        "if (flags & Mask{1}.bits) { s += 1; } if (Mask{2}.ok()) { s += 10; } "
        "if (two == Mask{2}.bits) { s += 100; } s += 1000 * Word{two}.of();",
        6111,
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_headers_declare_variables(tmp_path, target, case):
    body, wanted = CASES[case]
    buffers = [("f", [0.0] * 2), ("f", [1.0, 2.0])]
    source = SOURCE.replace("BODY", body)
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[0] == wanted
