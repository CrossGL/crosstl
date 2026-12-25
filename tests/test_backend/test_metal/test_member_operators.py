"""Operators that a structure defines for itself, and other calls whose receiver is a computed structure."""

import pytest

import crosstl
from crosstl.backend.Metal.MetalCrossGLCodeGen import (
    MetalIndexedComponentTypeResolutionError,
    MetalSourceOverloadResolutionError,
)
from tests.test_translator.test_memory_views import _results

TARGETS = ["vulkan", "directx"]
PRELUDE = """#include <metal_stdlib>
using namespace metal;
"""
# Each operator does something the built-in one on the members would not.
PAIR = """
struct Pair {
    int a, b;
    Pair operator+(Pair o) const { Pair r; r.a = a + o.a; r.b = b * o.b; return r; }
    Pair operator-() const { Pair r; r.a = -b; r.b = -a; return r; }
    Pair operator&(Pair o) const { Pair r; r.a = a & o.b; r.b = b & o.a; return r; }
    Pair operator<<(int n) const { Pair r; r.a = a << n; r.b = b; return r; }
    bool operator==(Pair o) const { return a == o.b; }
    bool operator!() const { return a == 0; }
    thread Pair& operator+=(Pair o) { if (o.a == 0) { return *this; } a += o.b; b += o.a; return *this; }
    device Pair& operator+=(Pair o) device { if (o.a == 0) { return *this; } a += o.b; b += o.a; return *this; }
    friend Pair operator*(Pair p, int n) { Pair r; r.a = p.a * n; r.b = p.b + n; return r; }
    int operator[](int i) const { return i == 0 ? b : a; }
    int sum() const { return a + b; }
};
"""
TEMPLATE = """
template <typename T, int N>
struct Vec {
    T v[N];
    Vec operator+(thread const Vec& o) const {
        Vec r;
        for (int i = 0; i < N; ++i) { r.v[i] = v[i] + 2 * o.v[i]; }
        return r;
    }
    Vec doubled() const { Vec r = *this; for (int i = 0; i < N; ++i) { r.v[i] *= 2; } return r; }
    T operator[](int i) const { return v[N - 1 - i]; }
    T last() const { return v[N - 1]; }
};
template <> struct Vec<int, 1> {
    int v;
    Vec doubled() const { Vec r; r.v = v * 3; return r; }
};
"""


def _kernel(declarations, body, parameters=""):
    return f"""{PRELUDE}{declarations}
kernel void run(device int* o [[buffer(0)]]{parameters}) {{
{body}
}}
"""


def _run(tmp_path, target, source, *buffers):
    results = _results(tmp_path, target, source, ".metal", [[0] * 8, *buffers])
    return [
        [word - (1 << 32) if word >> 31 else word for word in words]
        for words in results
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_member_operators_compute_what_their_bodies_say(tmp_path, target):
    body = """
    Pair x; x.a = 6; x.b = 5;
    Pair y; y.a = 3; y.b = 2;
    Pair s = x + y;
    o[0] = s.a * 100 + s.b;
    s = -(x + y * 2);
    o[1] = s.a * 100 + s.b;
    s = (x & y) << 3;
    o[2] = s.a * 100 + s.b;
    s = x.operator+(y);
    s += y;
    o[3] = s.a * 100 + s.b;
    Pair z; z.a = 0; z.b = 6;
    s += z;
    o[4] = (x == z ? 1 : 0) + (!z ? 2 : 0) + (!x ? 4 : 0) + s.a * 100;
    """
    words = _run(tmp_path, target, _kernel(PAIR, body))[0]
    # y * 2 is (6, 4); x + (6, 4) is (12, 20).
    assert words[:5] == [910, -2012, 1601, 1113, 1103]


@pytest.mark.parametrize("target", TARGETS)
def test_compound_operators_update_elements_of_buffers(tmp_path, target):
    body = """
    Pair y; y.a = 3; y.b = 2;
    pairs[1] += y;
    pairs[o[0]] += y;
    """
    source = _kernel(PAIR, body, ", device Pair* pairs [[buffer(1)]]")
    assert _run(tmp_path, target, source, [1, 2, 3, 4])[1] == [3, 5, 5, 7]


@pytest.mark.parametrize("target", TARGETS)
def test_templates_name_themselves_without_arguments(tmp_path, target):
    body = """
    Vec<int, 3> x;
    for (int i = 0; i < 3; ++i) { x.v[i] = i + 1; }
    Vec<int, 3> y = x + x.doubled();
    o[0] = y.v[0] * 10000 + y.v[1] * 100 + y.v[2];
    Vec<int, 1> w; w.v = 7;
    o[1] = w.doubled().v;
    """
    words = _run(tmp_path, target, _kernel(TEMPLATE, body))[0]
    assert words[:2] == [51015, 21]


@pytest.mark.parametrize("target", TARGETS)
def test_members_of_deduced_and_computed_structures(tmp_path, target):
    body = """
    Vec<int, 3> x;
    for (int i = 0; i < 3; ++i) { x.v[i] = i + 1; }
    auto y = x + x;
    o[0] = y.last();
    o[1] = y[0] * 100 + y[2];
    o[2] = (x + x)[1];
    o[3] = (x + x).doubled().last();
    const auto z = x.doubled();
    o[4] = z.last();
    Pair p; p.a = 1; p.b = 9;
    o[5] = (p + p).sum() + (p + p)[0];
    """
    words = _run(tmp_path, target, _kernel(PAIR + TEMPLATE, body))[0]
    assert words[:6] == [9, 903, 6, 18, 6, 164]


@pytest.mark.parametrize(
    "members, statement, operator",
    [
        # A result that refers to another object than the left operand has no value form.
        (
            "thread S& operator+=(thread S& o) { o.a += a; return o; }",
            "x += y;",
            r"operator \+=",
        ),
        # The index would advance twice.
        (
            "thread S& operator+=(S o) { a += o.a; return *this; }",
            "S t[2]; int i = 0; t[i++] += y;",
            r"operator \+=",
        ),
        (
            "thread int& operator[](int i) { return a; }",
            "auto z = x; z[1] = 3;",
            "aggregate subscript",
        ),
        ("", "x = x + y;", r"operator \+"),
    ],
)
def test_operators_without_a_function_are_refused(
    tmp_path, members, statement, operator
):
    """HLSL has built-in operators on structures, so such an expression would compile there and mean something else."""
    source = _kernel(
        f"struct S {{ int a; {members} }};", f"S x; S y; x.a = y.a = 1; {statement}"
    )
    path = tmp_path / "refused.metal"
    path.write_text(source)
    with pytest.raises(
        (MetalSourceOverloadResolutionError, MetalIndexedComponentTypeResolutionError),
        match=operator,
    ):
        crosstl.translate(str(path), backend="directx", format_output=False)
