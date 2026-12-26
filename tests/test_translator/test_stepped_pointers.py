"""Pointers that a loop moves, writes through a pointer that the statement steps, and differences of pointers."""

import pytest

from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEAD = """
#include <metal_stdlib>
using namespace metal;
struct P { float x; float y; };
void step(constant float*& p) { ++p; }
float take(constant float*& p) { float r = *p; p += 1; return r; }
float walk(thread const float* v, uint n) { float s = 0; while (n-- > 0) { s = s * 10 + *v; ++v; } return s; }
float back(thread const float* v, uint n) { float s = 0; for (; n > 0; n--, v--) { s = s * 10 + *v; } return s; }
void bump(thread float* v, uint n) { while (n-- > 0) { *v++ += 1; } }
void fill(device float* p, uint n) { do { *p++ = n; } while (--n); }
float total(constant float* p, uint n) { float s = 0; constant float* e = p + n; for (; p != e; ++p) { s += *p; } return s; }
kernel void run(constant float* a [[buffer(0)]], device float* o [[buffer(1)]]) {
  uint n = 3; float s = 0; float x[4] = {1, 2, 3, 4};
"""
# The body of the kernel and what it leaves in ``o``, as a C++ compiler computes it.
READS = {
    "while": (
        "constant float* v = a; while (n-- > 0) { s = s * 10 + *v; ++v; } o[0] = s;",
        [123],
    ),
    "for": (
        "constant float* v = a; for (uint i = 0; i < n; i++, v++) { s = s * 10 + v[0]; } o[0] = s;",
        [123],
    ),
    "do": (
        "constant float* v = a; do { s = s * 10 + *v; v += 1; } while (--n > 0); o[0] = s;",
        [123],
    ),
    "argument": (
        "for (uint i = 0; i < n; i++) { s = s * 10 + *a; ++a; } o[0] = s;",
        [123],
    ),
    "assigned": (
        "constant float* v = a; for (uint i = 0; i < 4; i++) { o[i] = *v; v = (i & 1) ? v + 1 : v + 2; }",
        [1, 3, 4, 6],
    ),
    "copied": (
        "constant float* v = a; constant float* w = a; for (uint i = 0; i < n; i++) { o[i] = *w; ++v; w = v; }",
        [1, 2, 3],
    ),
    "nested": (
        "constant float* r = a; for (uint i = 0; i < 2; i++) { constant float* p = r;"
        " for (uint j = 0; j < 2; j++) { o[i * 2 + j] = *p; ++p; } r += 3; }",
        [1, 2, 4, 5],
    ),
    "long steps": (
        "constant float* v = a + 3; long t = -1; for (uint i = 0; i < 3; i++) { o[i] = *v; v += t; }",
        [4, 3, 2],
    ),
    "by reference": (
        "constant float* v = a; for (uint i = 0; i < n; i++) { o[i] = *v; step(v); } o[3] = take(v) + take(v);",
        [1, 2, 3, 9],
    ),
    "helpers": (
        "o[0] = walk(x, 3); o[1] = back(x + 3, 3); bump(x, 2); o[2] = walk(x, 4); o[3] = total(a + 2, 4);",
        [123, 432, 2334, 18],
    ),
    "structures": (
        "constant P* q = (constant P*)a; for (uint i = 0; i < n; i++) { s += q->x; ++q; } o[0] = s; o[1] = q->y;",
        [9, 8],
    ),
    "shared": (
        "threadgroup float t[4]; threadgroup float* p = t; for (uint i = 0; i < 4; i++) { *p++ = i; }"
        " while (p != t) { --p; *o++ = *p; }",
        [3, 2, 1, 0],
    ),
}
WRITES = {
    "copy": (
        "device float* d = o; constant float* v = a; for (uint i = 0; i < n; i++) *d++ = *v++;",
        [1, 2, 3, 8],
    ),
    "compound": (
        "device float* d = o; constant float* v = a; while (n--) { *d++ += *v++; } *d -= 1;",
        [6, 8, 10, 7],
    ),
    "prefix": (
        "device float* d = o; for (uint i = 0; i < n; i++) { *++d = 3; }",
        [5, 3, 3, 3],
    ),
    "backwards": (
        "device float* d = o + 3; for (uint i = 0; i < n; i++) { *d-- -= 3; }",
        [5, 3, 4, 5],
    ),
    "switch": (
        "device float* d = o; switch (n) { case 3: *d++ = 1; *d++ = 2; break; default: break; } *d = 4;",
        [1, 2, 4, 8],
    ),
    "loop step": (
        "device float* d = o; constant float* v = a; for (uint i = 0; i < n; i++, *d++ = *v++) { }",
        [1, 2, 3, 8],
    ),
    "condition": (
        "device float* d = o; if (n > 2 && ((*d++ = 3) > 2)) { *d = 1; }",
        [3, 1, 7, 8],
    ),
    "helper": ("fill(o, 2); fill(o + 3, 1);", [2, 1, 7, 1]),
}
DIFFERENCES = {
    "counts": (
        "constant float* p = a; while (*p < 5) { p++; } int d = p - a;"
        " o[0] = p - a; o[1] = float(p - a) + d; o[2] = (a + 6) - p; o[3] = a - p;",
        [4, 8, 2, -4],
    ),
    "addresses": (
        "constant float* p = &a[3]; o[0] = p - &a[1]; o[1] = &a[4] - p; o[2] = (p - a) * 2; o[3] = (a - p) / 2;",
        [2, 1, 6, -1],
    ),
    "views": (
        "constant float2* p = (constant float2*)a; constant float2* q = p + 3; o[0] = q - p;"
        " thread float* v = x; while (*v < 3) { ++v; } o[1] = v - x;",
        [3, 2],
    ),
}
CASES = {
    f"{group}: {name}": case
    for group, cases in (
        ("read", READS),
        ("write", WRITES),
        ("difference", DIFFERENCES),
    )
    for name, case in cases.items()
}


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("name", CASES)
def test_values(tmp_path, name, target):
    body, expected = CASES[name]
    before = [5, 6, 7, 8]
    buffers = [("f", [1, 2, 3, 4, 5, 6, 7, 8]), ("f", before)]
    source = HEAD + body + "\n}\n"
    if (name, target) == ("write: condition", "rust"):
        # An assignment has no value in Rust.
        with pytest.raises(RustLoweringRefused, match="assignment used as a value"):
            kernel_values(tmp_path, source, target, buffers, 1)
        return
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert values[1] == expected + before[len(expected) :]
