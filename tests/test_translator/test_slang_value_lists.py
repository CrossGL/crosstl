"""Slang's initializer lists, ``S(a)`` and ``(S)a``: a value for each member first, else one component after the other.

The expected values are those of slangc 2026.20 on lavapipe.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

STRUCTURES = """RWStructuredBuffer<int> a;
RWStructuredBuffer<float> o;
struct A { float2 y; int x; };
struct B { float2 y; float2 z; };
struct C { A a; int z; };
struct F { float3 y; float s = 9; };
struct G { int k[2]; float2 z; };
struct H { float2x2 m; int k; };
static int n = 0;
void put(float v) { o[n] = v; n += 1; }
void put(float2 v) { put(v.x); put(v.y); }
void put(float2x2 m) { put(m[0]); put(m[1]); }
void put(A v) { put(v.y); put(float(v.x)); }
void put(B v) { put(v.y); put(v.z); }
void put(C v) { put(v.a); put(float(v.z)); }
void put(F v) { put(v.y.x); put(v.y.yz); put(v.s); }
void put(G v) { put(float(v.k[0])); put(float(v.k[1])); put(v.z); }
void put(H v) { put(v.m); put(float(v.k)); }
[shader("compute")][numthreads(1, 1, 1)]
void main() {
    int i = a[0], j = a[1];
    float2 v = float2(1.5, 2.5);
"""
PROGRAMS = {
    "members": (
        """A p = {i}; put(p); A q = {i, j}; put(q); A r = {i, j, 7}; put(r); A s = {{i}, j}; put(s);
        A t = {{i, j}, 7}; put(t); A u = {v, i}; put(u); B w = {i, j}; put(w); B x = {v, i}; put(x);""",
        [5, 5, 0, 5, 5, 3, 5, 3, 7, 5, 5, 3, 5, 3, 7, 1.5, 2.5, 5]
        + [5, 5, 3, 3, 1.5, 2.5, 5, 5],
    ),
    "nested": (
        """C p = {i}; put(p); C q = {{i, j}, 7}; put(q); C r = C(i); put(r); C s = (C)1; put(s);
        F t = {i, j, 7}; put(t); F u = {{v, i}, j}; put(u); F w = {i}; put(w);
        G x = {{i}, j}; put(x);""",
        [5, 0, 0, 0, 5, 5, 3, 7, 5, 0, 0, 0, 1, 0, 0, 0, 5, 3, 7, 9]
        + [1.5, 2.5, 5, 3, 5, 5, 5, 9, 5, 0, 3, 3],
    ),
    "casts": (
        """A p = (A)i; put(p); A q = A(i); put(q); A r; r = {i, j}; put(r); put(A(v)); A s = (A)0; put(s);
        A t[2] = {{i, j}, 7}; put(t[0]); put(t[1]);""",
        [5, 5, 0, 5, 5, 0, 5, 5, 3, 1.5, 2.5, 0, 0, 0, 0, 5, 5, 3, 7, 0, 0],
    ),
    "matrices": (
        """float2x2 p = {i, j}; put(p); float2x2 q = {v, i}; put(q); float2x2 r = {i, j, 7}; put(r);
        float2x2 s = {i}; put(s); float2x2 t = {i, j, 7, 8}; put(t); H u = {i, j}; put(u);
        H w = {v, v}; put(w); H x = {i, j, 7, 8, 9}; put(x);""",
        [5, 5, 3, 3, 1.5, 2.5, 5, 5, 5, 3, 7, 0, 5, 5, 5, 5, 5, 3, 7, 8]
        + [5, 5, 5, 5, 3, 1.5, 2.5, 1.5, 2.5, 0, 5, 3, 7, 8, 9],
    ),
    "vectors": (
        """float2 p = {i}; put(p); float3 q = {i, j}; put(q.x); put(q.yz); float3 r = {v, i}; put(r.x);
        put(r.yz); float2 s[2] = {i, j, 7}; put(s[0]); put(s[1]); float2 t[2] = {{i}, v}; put(t[0]); put(t[1]);
        float2x2 u[2] = {v, i}; put(u[0]); put(u[1]);""",
        [5, 5, 5, 3, 0, 1.5, 2.5, 5, 5, 3, 7, 0, 5, 5, 1.5, 2.5]
        + [1.5, 2.5, 5, 0, 0, 0, 0, 0],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("program", PROGRAMS)
def test_lists_fill_the_members_that_slangc_fills(tmp_path, program, target):
    body, expected = PROGRAMS[program]
    buffers = [("i", [5, 3]), ("f", [0.0] * len(expected))]
    source = f"{STRUCTURES}{body} }}\n"
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".slang")
    assert values[1] == pytest.approx(expected)
