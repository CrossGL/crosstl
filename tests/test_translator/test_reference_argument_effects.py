"""A Metal reference names its argument for the whole call, also when another argument of the call changes it.

HLSL, GLSL, WGSL and Slang functions took their argument from before the other arguments were evaluated, and most
targets passed ``const`` references that way. The expected values are those of the same source compiled by clang++.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# Structures, numbers and arrays, in statements, a branch of ?: and a loop's condition.
REFERENCES = _HEADER + """
struct S { float x; float y; };
float steps(thread S& a) { a.x++; return 1; }
float after(thread S& a, float v) { return a.x * 10 + v; }
float before(float v, thread S& a) { return a.x * 10 + v; }
float nested(thread S& a) { return after(a, steps(a)); }
float two(thread S& a, thread S& b) { return after(a, steps(b)); }
float quiet(thread S& a, float v) { return 7 + v; }
int bump(thread int& a) { a = a * 3 + 1; return 2; }
int plain(thread int& a, int v) { a += v; return a; }
int wide(thread int (&a)[3], int v) { return a[1] * 10 + v; }
int step3(thread int (&a)[3]) { a[1] += 5; return 3; }
int keep(int v, thread int& a, int w, thread int& b) { b += 1; return v + a * 10 + w * 100 + b * 1000; }
kernel void k(device float* o [[buffer(0)]]) {
  S s; s.x = 1; s.y = 2;
  o[0] = after(s, steps(s));
  o[1] = s.x;
  o[2] = before(steps(s), s);
  o[3] = nested(s);
  o[4] = two(s, s);
  o[5] = after(s, s.x = 9);
  o[6] = quiet(s, steps(s)); o[7] = s.x;
  int n = 1; o[8] = plain(n, bump(n)); o[9] = n;
  int t[3] = {1, 2, 3}; o[10] = wide(t, step3(t));
  int i = 1; o[11] = plain(t[i], bump(t[1])); o[12] = t[1]; o[13] = t[2]; o[14] = i;
  o[15] = keep(n, i, bump(i), n); o[16] = n + i;
  o[17] = plain(t[0], bump(t[0]) + bump(i)); o[18] = t[0]; o[19] = i;
  o[20] = i > 5 ? plain(n, bump(n)) : 4; o[21] = n;
  int all = 0; for (int j = 0; j < 2 && plain(i, bump(i)) > 0; j++) { all += i; } o[22] = all;
}
"""

REFERENCES_VALUES = [
    21,
    2,
    31,
    41,
    51,
    99,
    8,
    10,
    6,
    6,
    73,
    24,
    24,
    3,
    1,
    7246,
    11,
    8,
    8,
    13,
    24,
    24,
    171,
]

# Methods, members, pointers, threadgroup and device memory.
MEMORY = _HEADER + """
struct Rng {
  uint s;
  uint next() { s = s * 5 + 3; return s & 15; }
  uint mix(uint v) { s += v; return s * 2; }
  uint peek(uint v) const { return s * 10 + v; }
  void add(uint v) { s += v; }
};
struct Holder { Rng r; uint v[3]; uint2 w; };
uint nextv(thread uint& a) { a = a * 5 + 3; return a & 15; }
void into(thread uint& a, uint v) { a += v; }
uint tgn(threadgroup uint& a) { a = a * 5 + 3; return a & 15; }
uint tgm(threadgroup uint& a, uint v) { a += v; return a; }
uint dn(device uint& a) { a = a * 5 + 3; return a & 15; }
uint dm(device uint& a, uint v) { a += v; return a; }
uint pn(thread uint* a) { *a = *a * 5 + 3; return *a & 15; }
uint pm(thread uint* a, uint v) { *a += v; return *a; }
kernel void k(device uint* o [[buffer(0)]], device uint* d [[buffer(1)]]) {
  threadgroup uint g[2];
  Rng r; r.s = 1;
  o[0] = r.mix(r.next()); o[1] = r.s;
  o[2] = r.peek(r.next()); o[3] = r.s;
  r.add(r.next()); o[4] = r.s;
  Holder h; h.r = r; h.v[0] = 1; h.v[1] = 2; h.v[2] = 3; h.w = uint2(4, 5);
  o[5] = h.r.mix(h.r.next()); o[6] = h.r.s;
  into(h.v[1], nextv(h.v[1])); o[7] = h.v[1];
  into(h.v[1], nextv(h.v[2])); o[8] = h.v[1];
  g[0] = 2; g[1] = 3;
  o[9] = tgm(g[0], tgn(g[0])); o[10] = g[0];
  o[11] = dm(d[0], dn(d[0])); o[12] = d[0];
  uint n = 6;
  o[13] = pm(&n, pn(&n)); o[14] = n;
  while (r.mix(r.next()) < 900) { n++; } o[15] = r.s; o[16] = n;
  if (r.peek(r.mix(r.next())) > 3 && r.mix(r.next()) > 5) { o[17] = r.s; }
  uint x = n > 3 ? r.mix(r.next()) : 5; o[18] = x + r.peek(r.next()) * 2;
  o[19] = r.s;
}
"""

MEMORY_VALUES = [
    32,
    16,
    833,
    83,
    420,
    4220,
    2110,
    26,
    28,
    26,
    26,
    48,
    48,
    34,
    34,
    2110,
    34,
    52826,
    26942146,
    1320693,
]

# What is passed as a copy: const references, methods and pointers.
CONSTANTS = _HEADER + """
struct S { uint x; uint y[3]; uint get(uint v) const { return x * 10 + v; } uint next() { x = x * 5 + 3; return x & 15;}
  uint both(uint v) { x += v; return x; } };
uint nx(thread uint& a) { a = a * 5 + 3; return a & 15; }
uint nxs(thread S& a) { a.x = a.x * 5 + 3; a.y[1] += 2; return a.x & 15; }
uint c1(const thread uint& a, uint v) { return a * 10 + v; }
uint c2(thread const S& a, uint v) { return a.x * 10 + v + a.y[1]; }
uint c3(const thread uint* a, uint v) { return *a * 10 + v; }
uint c4(const thread uint (&a)[3], uint v) { return a[1] * 10 + v; }
uint c5(uint a, uint v) { return a * 10 + v; }
uint c6(const device uint& a, uint v) { return a * 10 + v; }
uint c7(threadgroup const uint* a, uint v) { return a[1] * 10 + v; }
uint c8(const thread uint* a, uint v) { return a[1] * 10 + v; }
uint dn(device uint& a) { a = a * 5 + 3; return a & 15; }
uint tn(threadgroup uint& a) { a = a * 5 + 3; return a & 15; }
template<typename T> uint c9(const thread T& a, T v) { return a * 10 + v; }
kernel void k(device uint* o [[buffer(0)]]) {
  threadgroup uint g[2]; g[1] = 4;
  uint n = 1; S s; s.x = 1; s.y[0] = 1; s.y[1] = 2; s.y[2] = 3;
  o[0] = c1(n, nx(n));
  o[1] = c2(s, nxs(s));
  o[2] = c3(&n, nx(n));
  o[3] = c4(s.y, nx(s.y[1]));
  o[4] = s.get(s.next());
  o[5] = s.both(s.next());
  o[20] = 3; o[6] = c6(o[20], dn(o[20]));
  o[7] = c7(g, tn(g[1]));
  o[8] = c8(s.y, nx(s.y[1]));
  o[9] = c9(n, nx(n));
  uint m = 0; for (uint i = 0; i < 3 && c1(n, nx(n)) > 1; i++) { m += n > 5 ? s.get(s.next()) : c1(n, nx(n)); }
  o[10] = m; o[11] = n; o[12] = s.x;
}
"""

CONSTANTS_VALUES = [
    88,
    92,
    441,
    237,
    441,
    228,
    182,
    237,
    1186,
    2190,
    354554,
    27343,
    28593,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    18,
]

# Overloads, templates and nested calls, in every kind of statement and expression.
PLACES = _HEADER + """
struct P { uint a; uint b[4]; };
struct Gen { uint s; P p;
  uint next() { s = s * 5 + 3; return s & 15; }
  uint2 next2() { uint a = next(); return uint2(a, next()); }
  P nextp() { P q; q.a = next(); q.b[0] = next(); q.b[1] = s; q.b[2] = 1; q.b[3] = 2; return q; }
  uint peek(uint v) const { return s * 10 + v; }
  uint peek2(uint2 v) const { return s * 10 + v.x + v.y * 7; }
  uint peekp(P v, uint w) const { return s * 10 + v.a + v.b[1] + w; }
  uint mix(uint v) { s += v; return s * 2 + 1; }
  uint nested() { return mix(peek(next()) + next()); }
};
uint nx(thread uint& a) { a = a * 5 + 3; return a & 15; }
uint add(thread uint& a, uint v) { a += v; return a; }
uint get(const thread uint& a, uint v) { return a * 10 + v; }
uint get(const thread uint& a, uint2 v) { return a * 100 + v.x + v.y; }
template<typename T> T tget(const thread T& a, T v) { return a * 10 + v; }
template<typename T> uint tany(const thread uint& a, T v) { return a * 10 + uint(v); }
uint first(uint u, const thread uint& a, uint v, uint w) { return u * 1000 + a * 100 + v * 10 + w; }
uint deep(thread Gen& g, thread uint& n) { return get(n, add(g.s, nx(n))) + g.peek(add(n, g.next())); }
uint same(thread uint& n, thread uint& m) { return get(n, nx(m)); }
uint ptr(const thread uint* p, uint v) { return p[1] * 10 + v; }
uint ret(thread uint& n) { if (n > 4) return get(n, nx(n)); return add(n, nx(n)); }
uint retc(thread uint& n) { return n > 40 ? get(n, nx(n)) : get(n, nx(n)) + 1; }
kernel void run(device uint* o [[buffer(0)]]) {
  Gen g; g.s = 1; g.p.a = 2; for (uint i = 0; i < 4; i++) g.p.b[i] = i + 1;
  uint n = 1, k = 0;
  o[k++] = g.peek2(g.next2()); o[k++] = g.peekp(g.nextp(), g.next()); o[k++] = g.nested(); o[k++] = g.s;
  o[k++] = get(n, uint2(nx(n), nx(n))); o[k++] = get(n, nx(n) + nx(n)); o[k++] = tget(n, nx(n)); o[k++] = tany(n, float(nx(n)) * 2.0f);
  o[k++] = first(n, n, nx(n), n); o[k++] = first(nx(n), n, 3, nx(n)); o[k++] = deep(g, n); o[k++] = g.s + n;
  o[k++] = same(n, n); o[k++] = ptr(g.p.b, nx(g.p.b[1])); o[k++] = get(g.p.b[g.p.a - 1], nx(g.p.b[1]));
  uint c0 = 3; o[k++] = ret(n); o[k++] = retc(n); o[k++] = 5 + get(n, nx(n)) * 2; o[k++] = c0 + get(c0, nx(n));
  o[k++] = get(n, nx(n)) + get(n, nx(n)); o[k++] = get(n, get(n, nx(n))); o[k++] = get(n, add(n, nx(n)));
  if (get(n, nx(n)) > 100) { o[k++] = n; } else if (get(n, nx(n)) > 5) { o[k++] = 7; }
  if (n > 1000000) { o[k++] = 1; } else if (add(n, nx(n)) > 5) { o[k++] = n; }
  uint c = 0; do { c++; } while (c < 5 && (add(n, nx(n)) & 7) != 2); o[k++] = c; o[k++] = n;
  for (uint i = add(c, nx(c)); i < 100000 && add(n, nx(n)) != 5; i = add(i, nx(i))) { c += n; } o[k++] = c;
  switch (add(n, nx(n)) & 3) { case 0: o[k++] = get(n, nx(n)); break; case 1: { o[k++] = add(n, nx(n)); break; } default: o[k++] = tget(n, nx(n)); }
  // The right side sets i to 8 before the subscript is evaluated.
  o[k++] = 1; uint t[9] = {1, 2, 3, 0, 0, 0, 0, 0, 0}; uint i = 1;
  t[i] = get(i, nx(i)); o[k++] = t[1]; o[k++] = i; o[48] = t[8];
  bool b = n > 3 && get(n, nx(n)) > 3 || add(n, nx(n)) > 2; o[k++] = b ? n : 0;
  uint2 v = uint2(get(n, nx(n)), n); o[k++] = v.x; o[k++] = v.y;
  const uint w = add(n, nx(n)); o[k++] = w;
  o[(add(n, nx(n)) & 1) + 50] = 9; o[k++] = n;
}
"""

PLACES_VALUES = [
    515,
    55795,
    820355,
    410177,
    4319,
    10945,
    54692,
    273460,
    41151658,
    341805830,
    208907490,
    19140753,
    854492535,
    143,
    684,
    4272462692,
    4182444261,
    3169736889,
    42,
    1507064033,
    1105620906,
    892974014,
    3529509861,
    1,
    3,
    3102068882,
    2891625696,
    927660695,
    1,
    2,
    8,
    2611313996,
    1716680965,
    171668095,
    858340492,
    4291702478,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    88,
    0,
    9,
]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, expected",
    [
        (REFERENCES, REFERENCES_VALUES),
        (MEMORY, MEMORY_VALUES),
        (CONSTANTS, CONSTANTS_VALUES),
        (PLACES, PLACES_VALUES),
    ],
    ids=["references", "memory", "constants", "places"],
)
def test_calls_see_what_their_arguments_write(tmp_path, source, expected, target):
    kind = "f" if source is REFERENCES else "I"
    buffers = [(kind, [0] * len(expected))]
    if source is MEMORY:
        buffers.append(("I", [9, 9]))
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert list(values[0]) == expected


MIX = _HEADER + """
uint next(thread uint& seed) { seed = seed * 5 + 3; return seed; }
uint peek(const thread uint& seed, uint v) { return seed + v; }
uint join(thread uint& seed, uint v) { seed += v; return seed; }
uint reads(thread uint& seed) { return seed; }
kernel void k(device uint* o [[buffer(0)]]) {
  uint n = 1, m = 2;
  o[0] = CALL;
}
"""


def _written(tmp_path, call, target):
    path = tmp_path / "k.metal"
    path.write_text(MIX.replace("CALL", call))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "cuda", "opencl"])
def test_the_writing_argument_comes_first(tmp_path, target):
    code = _written(tmp_path, "peek(n, next(n))", target)
    assert re.search(r"uint (\w+) = next\(&?n\); o\[0\] = peek\(n, \1\);", code)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "cuda"])
def test_a_conditional_argument_stays_in_its_branch(tmp_path, target):
    code = _written(tmp_path, "m > 1 ? peek(n, next(n)) : 0", target)
    assert re.search(r"\((\w+) = next\(n\)\), peek\(n, \1\)", code)


@pytest.mark.parametrize("call", ["peek(n, next(m))", "join(n, reads(n))"])
def test_other_calls_stay_as_they_are(tmp_path, call):
    assert f"o[0] = {call};" in _written(tmp_path, call, "slang")


def test_hlsl_passes_the_variable_itself(tmp_path):
    code = _written(tmp_path, "join(n, reads(n))", "directx")
    assert re.search(r"\((\w+) = reads\(n\), join\(n, \1\)\)", code)


def test_metal_output_keeps_its_references(tmp_path):
    call = "peek(n, next(n))"
    assert f"o[0] = {call};" in _written(tmp_path, call, "metal")


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
def test_inout_parameters_of_other_languages_copy_at_their_turn(tmp_path, target):
    source = (
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer B { int o[]; };\n"
        "int bump(inout int n) { n = n * 3 + 1; return 2; }\n"
        "int put(inout int n, int v) { n = n * 10 + v; return n; }\n"
        "void main() { int n = 1; o[0] = put(n, bump(n)); o[1] = n; }\n"
    )
    dx_layout = target == "directx"
    values = kernel_values(
        tmp_path, source, target, [("i", [0, 0])], 1, ".comp", dx_layout=dx_layout
    )
    assert values == [[12, 12]]
