"""Constructors that keep the address of a reference parameter, or of a part of it: writes through it reach the caller."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = tuple(target for target in VALUE_TARGETS if target != "rust")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Item { float x; float y; };
struct Result { float4 color; float depth; float list[3]; Item items[2]; };

struct Whole {
    thread Result* result;
    Whole(thread Result& r) : result(&r) {}
    void run(float x) { result->depth = x; }
};
struct Members {
    thread float4* color;
    thread float* depth;
    Members(thread Result& r) : color(&r.color), depth(&r.depth) {}
    void run(float x) { *color = float4(x, 2.0, 3.0, 4.0); *depth += x; }
};
struct Listed {
    thread float* list;
    Listed(thread Result& r) : list(r.list) {}
    void run(float x) { list[1] = x; list[2] += list[1]; }
};
struct Element {
    thread float* y;
    Element(thread Result& r) : y(&r.items[1].y) {}
    void run(float x) { *y = x; }
};
struct Outer {
    Members members;
    int factor;
    Outer(thread Result& r, int n) : members(r), factor(n) {}
    void run(float x) { members.run(x * factor); }
};
struct Written {
    thread float* depth;
    float x;
    Written(thread Result& r, thread float* d) : depth(d), x(r.color.x) { r.color.x = 9.0; }
    void run(float value) { *depth = x + value; }
};
Members made(thread Result& r) { return Members(r); }

kernel void values(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    Result r;
    r.color = float4(0.0);
    r.depth = 1.0;
    for (int i = 0; i < 3; i++) r.list[i] = 10.0 * i;
    r.items[0].y = 1.0;
    r.items[1].y = 2.0;
    DECLARATION
    kept.run(in[0]);
    out[0] = r.color.x;
    out[1] = r.depth;
    out[2] = r.list[1];
    out[3] = r.list[2];
    out[4] = r.items[1].y;
}
"""
CASES = {
    "whole": ("Whole kept(r);", [0, 5, 10, 20, 2]),
    "members": ("Members kept(r);", [5, 6, 10, 20, 2]),
    "array": ("Listed kept(r);", [0, 1, 5, 25, 2]),
    "element": ("Element kept(r);", [0, 1, 10, 20, 5]),
    "nested": ("Outer kept(r, 2);", [10, 11, 10, 20, 2]),
    "written": ("Written kept(r, &r.depth);", [9, 5, 10, 20, 2]),
    "returned": ("Members kept = made(r);", [5, 6, 10, 20, 2]),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_writes_through_a_kept_address_reach_the_caller(tmp_path, target, case):
    declaration, expected = CASES[case]
    values, _inputs = kernel_values(
        tmp_path,
        SOURCE.replace("DECLARATION", declaration),
        target,
        [("f", [0.0] * 5), ("f", [5.0])],
        1,
    )
    assert values[:5] == expected
