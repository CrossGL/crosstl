"""``x = y`` and ``x += y`` of structures that define the operator, and operators that take a reference."""

import pytest

import crosstl
from crosstl.backend.Metal.implicit_constructor_conversions import (
    MetalAssignmentOperatorError,
)
from tests.metal_case_helpers import CASE_TARGETS, case_kernel, check_cases

# Copying adds one, so a result shows which assignments ran the operator.
DECLARATIONS = """
struct S {
    int v; int w;
    thread S& operator=(int x) thread { v = x * 2; w = 1; return *this; }
    thread S& operator=(const thread S& o) thread { v = o.v + 1; w = o.w; return *this; }
    thread S& operator+=(const thread S& o) thread { v += o.v; w += o.w; v += o.v; return *this; }
    void set(int n) thread { *this = n; }
};
struct Holder { S s; S t[2]; };
int value(S s) { return s.v; }
void refill(thread S& q, int n) { q = n; q += q; }
struct Void { int v; void operator=(int x) thread { v = x * 2; } };
struct Early {
    int v;
    thread Early& operator=(int x) thread { if (x < 0) { v = 0; return *this; } v = x * 2; return *this; }
};
struct Both {
    float v;
    thread Both& operator=(int x) thread { v = x * 2; return *this; }
    thread Both& operator=(float x) thread { v = x * 3; return *this; }
};
struct Built {
    float v;
    Built() : v(0) {}
    Built(float2 q) : v(q.x + q.y) {}
    thread Built& operator=(float x) thread { v = x * 3; return *this; }
};
struct Defaulted {
    float v;
    Defaulted() : v(0) {}
    Defaulted(float q) : v(q + 1) {}
    thread Defaulted& operator=(const thread Defaulted&) thread = default;
};
template <typename T> struct V {
    T v;
    thread V& operator=(T x) thread { v = x + 1; return *this; }
    thread V& operator*=(const thread V& q) thread { v *= q.v; return *this; }
};
struct Shared { int v; threadgroup Shared& operator=(int x) threadgroup { v = x * 2; return *this; } };
struct Plain { int v; };
thread Plain& operator+=(thread Plain& a, const thread Plain& b) { a.v += b.v; a.v += b.v; return a; }
"""
START = "S a; a.v = 1; a.w = 5; "
CASES = {
    "a copy, not a declaration": (
        START + "S b; b = a; S c = a; o[0] = b.v; o[1] = b.w; o[2] = c.v;",
        [2, 5, 1],
    ),
    "a chain of copies": (START + "S b, c; b = c = a; o[0] = b.v; o[1] = c.v;", [3, 2]),
    "a chain from a number": ("S b, c; b = c = 4; o[0] = b.v; o[1] = c.v;", [9, 8]),
    "an operand that is the object": (
        START + "a += a; o[0] = a.v; o[1] = a.w;",
        [4, 10],
    ),
    "two objects": (
        START + "S b; b.v = 3; b.w = 0; b += a; o[0] = b.v; o[1] = b.w;",
        [5, 5],
    ),
    "members": (
        "Holder t; t.s.v = 2; t.s.w = 0; t.t[0] = t.s; t.t[1] = 5; t.s += t.t[0];"
        " o[0] = t.t[0].v; o[1] = t.t[1].v; o[2] = t.s.v;",
        [3, 10, 8],
    ),
    "elements": (
        "S a[3]; for (int i = 0; i < 3; i++) { a[i] = i + 1; } a[1] += a[2]; int j = 1; a[j] += a[j];"
        " o[0] = a[0].v; o[1] = a[1].v; o[2] = a[2].v;",
        [2, 64, 6],
    ),
    "a reference parameter": (START + "refill(a, 2); o[0] = a.v;", [16]),
    "the object itself in a member": (START + "a.set(4); o[0] = a.v;", [8]),
    "a condition": (START + "S b; if ((b = a).v == 2) { o[0] = b.v; }", [2]),
    "an argument": (START + "S b; o[0] = value(b = a) + b.v;", [4]),
    "calls by name": (
        START + "S b; b.operator=(a); b.operator=(7); b.operator+=(b); o[0] = b.v;",
        [56],
    ),
    "no result": ("Void s; s = 4; o[0] = s.v;", [8]),
    "an early return": ("Early s; s = 4; o[0] = s.v; s = -3; o[1] = s.v;", [8, 0]),
    "overloads": ("Both s; s = 4; o[0] = s.v; s = 1.5f; o[1] = s.v;", [8, 4.5]),
    "a constructor beside the operator": (
        "Built s; s = 4; o[0] = s.v; s = float2(1, 2); o[1] = s.v; s = Built(float2(2, 3)); o[2] = s.v;",
        [12, 3, 5],
    ),
    "a defaulted operator": ("Defaulted s; s = 4.0f; o[0] = s.v;", [5]),
    "a template": (
        "V<float> a; a = 2.0f; V<int> b; b = 3; a *= a; b *= b; o[0] = a.v; o[1] = b.v;",
        [9, 16],
    ),
    "threadgroup memory": ("threadgroup Shared p[2]; p[1] = 4; o[0] = p[1].v;", [8]),
    "a free operator": (
        "Plain s; s.v = 1; s += s; o[0] = s.v; Plain t; t.v = 5; s += t; o[1] = s.v; o[2] = (t += s).v;",
        [4, 14, 33],
    ),
}


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_assignments_run_the_operator(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)


def test_the_operator_of_an_element_in_device_memory(tmp_path):
    source = """#include <metal_stdlib>
    using namespace metal;
    struct Cell { int v; device Cell& operator=(int x) device { v = x * 2; return *this; } };
    kernel void run(device Cell* cells [[buffer(0)]], uint i [[thread_position_in_grid]]) { cells[i] = 4; }
    """
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "crosstl_metal_operator_assign__Cell__int(" in code


def test_an_operator_template_is_refused(tmp_path):
    declarations = """
    struct S {
        float v;
        template <typename U> thread S& operator=(U x) thread { v = float(x) + 1; return *this; }
    };
    """
    source = case_kernel(declarations, {"template": ("S s; s = 4; o[0] = s.v;", [5])})
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    with pytest.raises(MetalAssignmentOperatorError):
        crosstl.translate(str(path), backend="opengl")
