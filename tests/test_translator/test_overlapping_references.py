"""A reference is another name for its argument, also when a call gives a function two parts of one variable.

``grow(s, s.a)`` lost a write in every target: HLSL, GLSL and Slang pass both parameters by value-result, SPIR-V and
WGSL output passed ``const`` references as copies, and WGSL refused two pointers to one variable. The expected values
are those of the same source compiled by clang++.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
_KERNEL = (
    "kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]], "
    "device const int* ix [[buffer(2)]], uint i [[thread_position_in_grid]]) {"
)
INPUT = [float(k + 5) for k in range(64)]

# A structure, an array or a vector and a part of it, and one variable twice.
MEMBERS = (
    _HEADER
    + """
struct S { float a; float b; float v[3]; float3 w; };
void grow(thread S& s, thread float& x) { x = x + 2.0f; s.b = s.b + s.a; }
void both(thread float& x, thread float& y) { x = x + 1.0f; y = y * 2.0f; }
void arr(thread float (&v)[3], thread float& x) { x = 9.0f; v[1] = v[0] + v[2]; }
void vec(thread float3& v, thread S& s) { v.x = v.x + 1.0f; s.w.y = v.x + s.w.x; }
"""
    + _KERNEL
    + """
  S s = { in[i], 3.0f, { 1.0f, 2.0f, in[i] }, float3(in[i], 1.0f, 2.0f) };
  grow(s, s.a);
  out[i * 8] = s.a; out[i * 8 + 1] = s.b;
  both(s.a, s.a);
  out[i * 8 + 2] = s.a;
  arr(s.v, s.v[0]);
  out[i * 8 + 3] = s.v[0]; out[i * 8 + 4] = s.v[1];
  vec(s.w, s);
  out[i * 8 + 5] = s.w.x; out[i * 8 + 6] = s.w.y;
  float k = in[i];
  both(k, k);
  out[i * 8 + 7] = k;
}
"""
)
MEMBERS_VALUES = [7, 10, 16, 9, 14, 6, 12, 12]

# Methods, const references, templates, overloads, a lambda and a local reference.
METHODS = (
    _HEADER
    + """
struct S { float a; float b; float v[3]; float3 w;
  void add(thread float& x) { x += 1.0f; b += a; }
  float peek(const thread float& x, float y) const { return x + y + a; }
};
void c1(const thread S& s, thread float& x) { x += 2.0f; x += s.a; }
void c2(thread S& s, const thread float& x) { s.a += 2.0f; s.b += x; }
template <typename T> void tt(thread T& s, thread float& x) { x += 2.0f; s.b += s.a; }
void el(thread float& x, thread float& y) { x += 1.0f; y += x; }
void el(thread float3& x, thread float3& y) { x += 1.0f; y += x; }
void swp(thread float& x, thread float& y) { float t = x; x = y; y = t; }
"""
    + _KERNEL
    + """
  S s = { in[i], 3.0f, { 1.0f, 2.0f, in[i] }, float3(in[i], 1.0f, 2.0f) };
  s.add(s.a);
  c1(s, s.a); c2(s, s.a); tt(s, s.a);
  out[i * 8] = s.a; out[i * 8 + 1] = s.b;
  int j = ix[i], k = ix[i + 1];
  el(s.v[j], s.v[k]);
  swp(s.v[j], s.v[k]);
  el(s.w, s.w);
  auto grow = [&](thread float& q) { q += 1.0f; s.b += s.a; };
  grow(s.a);
  thread float& r = s.a;
  c2(s, r);
  out[i * 8 + 2] = s.a; out[i * 8 + 3] = s.b; out[i * 8 + 4] = s.v[0]; out[i * 8 + 5] = s.v[1]; out[i * 8 + 6] = s.w.x;
}
"""
)
METHODS_VALUES = [20, 47, 23, 91, 1, 6, 12, 0]

# Indices that change, helpers that pass the parts on, and a generator that is its own argument.
INDICES = (
    _HEADER
    + """
struct R { uint s; float w; };
struct S { float a; float b; float v[4]; R r[2]; };
struct Rng { uint state; uint n;
  uint next(thread uint& c) { state = state * 3u + 1u; c += state; n++; return c; }
  uint twice(thread Rng& other) { state += 1u; other.state *= 2u; return state; }
};
float inner(thread S& s, thread float& x) { x += 1.0f; return s.a + x; }
float outer(thread S& s, thread float& x, float k) { float q = inner(s, x); { float s = 2.0f; x += s * k; } return q + s.a; }
void rec(thread float (&v)[4], thread float& x, int n) { for (int i = 0; i < n; i++) { x += v[0]; v[i] += 1.0f; } }
void three(thread S& s, thread float& x, const thread float& y, thread R& r) { x += y; r.w = s.a + y; s.r[1].w += 1.0f; s.b = r.w; }
void el(thread float& x, thread float& y, int f) { if (f > 0) { x += 1.0f; y += x; } }
float sum(const thread S& s, thread R& r) { r.w = 7.0f; return s.r[0].w + s.r[1].w; }
void ptr(thread S* p, thread float& x) { x = 4.0f; p->b = p->a + x; }
"""
    + _KERNEL
    + """
  S s = { in[i], 3.0f, { 1.0f, 2.0f, in[i], 4.0f }, { { 1u, 2.0f }, { 3u, 4.0f } } };
  int j = ix[i], k = ix[i + 1];
  out[0] = outer(s, s.a, 2.0f); out[1] = s.a;
  rec(s.v, s.v[j], 3); out[2] = s.v[0]; out[3] = s.v[1];
  three(s, s.a, s.a, s.r[j]); out[4] = s.a; out[5] = s.b; out[6] = s.r[1].w;
  out[7] = sum(s, s.r[k]);
  Rng g = { 5u, 0u };
  out[8] = float(g.next(g.state)); out[9] = float(g.state); out[10] = float(g.next(g.n)); out[11] = float(g.twice(g));
  int m = 0;
  float t[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
  el(t[m++], t[k - 1], 1); out[12] = t[0]; out[13] = t[1]; out[14] = float(m);
  thread S* p = &s;
  ptr(p, s.a); out[15] = s.b;
  ptr(&s, s.a); out[16] = s.b + s.a;
  out[17] = outer(s, s.v[1], 1.0f);
  uint u = 1u; el(t[u], t[ix[2]], int(u)); out[18] = t[1];
  const float c = inner(s, s.a) * 2.0f; out[19] = c;
}
"""
)
INDICES_VALUES = [
    22,
    10,
    2,
    8,
    20,
    41,
    41,
    9,
    32,
    32,
    99,
    196,
    4,
    2,
    1,
    8,
    12,
    17,
    6,
    20,
]

# A pointer and a reference.
POINTERS = (
    _HEADER
    + """
struct S { float a; float b; float v[4]; };
void ptr(thread S* p, thread float& x) { x = 4.0f; p->b = p->a + x; }
void pp(thread S* p, thread float* x) { *x += 4.0f; p->b = p->a + *x; }
void pc(thread float* x, const thread S& s) { *x += 4.0f; *x += s.a; }
void pa(thread float* v, thread float& x) { v[0] += 1.0f; x += v[0]; v[1] = x; }
"""
    + _KERNEL
    + """
  S s = { in[i], 3.0f, { 1.0f, 2.0f, in[i], 4.0f } };
  thread S* p = &s;
  ptr(p, s.a); out[0] = s.b;
  ptr(&s, s.a); out[1] = s.b;
  pp(p, &s.a); out[2] = s.b;
  pp(&s, &s.a); out[3] = s.b;
  pc(&s.a, s); out[4] = s.a;
  pa(s.v, s.v[0]); out[5] = s.v[1];
  pa(&s.v[1], s.v[ix[0]]); out[6] = s.v[2];
}
"""
)
POINTERS_VALUES = [8, 8, 16, 24, 32, 4, 10, 0]

# Structures in arrays, arrays of arrays, choices, conditions and loops.
NESTED = (
    _HEADER
    + """
struct S { float a; float b; float v[4]; };
struct Box { S s[2]; int n; };
template <typename T, int N> void add(thread T (&v)[N], thread T& x) { for (int i = 0; i < N; ++i) x += v[i]; }
void both(thread S& s, thread float& x) { x += 1.0f; s.b += s.a; }
void deep(thread Box& b, thread S& s, thread float& x, thread int& n) { x += 1.0f; s.b = b.s[1].a + b.s[0].a; b.n += 1; n *= 2; both(s, x); both(b.s[n & 1], x); }

void copy(const thread float& x, thread S& s) { s.a = 10.0f; s.b = x; s.v[0] = x + 1.0f; }
float pick(thread float& x, const thread float& y, const thread float& z) { x += 1.0f; return y * 10.0f + z; }
void sort2(thread float& x, thread float& y) { if (x > y) { float t = x; x = y; y = t; } }
void grid(thread float (&g)[2][2], thread float (&row)[2], thread float& x) { x = 5.0f; row[1] = g[0][0] + g[1][0]; g[0][1] = row[0]; }
"""
    + _KERNEL
    + """
  S s = { in[i], 3.0f, { 1.0f, 2.0f, in[i], 4.0f } };
  S t = s;
  int j = ix[i], k = ix[i + 1];
  add<float, 4>(s.v, s.v[2]); out[0] = s.v[2];
  Box b; b.s[0] = s; b.s[1] = t; b.n = 3;
  deep(b, b.s[j], b.s[j].a, b.n); out[1] = b.s[1].a; out[2] = b.s[1].b; out[3] = b.n; out[4] = b.s[0].b;
  copy(s.a, s); out[5] = s.b; out[6] = s.v[0];
  copy(j > 0 ? s.a : t.a, s); out[7] = s.b;
  both(j > 0 ? s : t, s.a); out[8] = s.b; out[9] = t.b;
  out[10] = pick(s.a, s.a, t.a); out[11] = pick(s.v[j], s.v[k], s.v[1]);
  float w[4] = { 4.0f, 3.0f, 2.0f, 1.0f };
  sort2(w[j], w[k + 1]); out[12] = w[1]; sort2(w[j], w[k]); out[13] = w[2];
  float g[2][2] = { { 1.0f, 2.0f }, { 3.0f, 4.0f } };
  grid(g, g[j], g[j][0]); out[14] = g[1][1]; out[15] = g[0][1];
  if (j > 0) { if (pick(s.a, s.a, s.b) > 0.0f) out[16] = s.a; }
  for (int q = 0; q < 2; ++q) { both(b.s[q], b.s[q].a); out[17] += b.s[q].b; }

}
"""
)
NESTED_VALUES = [20, 8, 18, 8, 8, 10, 11, 10, 21, 3, 125, 33, 2, 3, 6, 5, 13, 41, 0, 0]

# Other address spaces, small types, a matrix, and a vector's lane, which a const reference copies.
SPACES = _HEADER + """
struct S { float a; float b; };
struct H { half a; half b; uchar c; short2 d; bool e; };
void tg(threadgroup S& s, threadgroup float& x) { x += 2.0f; s.b += s.a; }
void dv(device float& x, device float& y) { x += 2.0f; y += x; }
void ds(device S& s, device float& x) { x += 2.0f; s.b += s.a; }
void nar(thread H& h, thread half& a, thread uchar& c, thread bool& e) { a += 1.0h; h.b += h.a; c += 250; h.d.x = short(h.c); e = !e; h.a = h.e ? 3.0h : 4.0h; }
void mx(thread float2x2& m, thread float2& c) { c += 1.0f; m[1] = m[0] + c; }
void ve(thread float3& v, const thread float& x) { v.x += 1.0f; v.y = x; }
kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                device const int* ix [[buffer(2)]], device S* q [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  threadgroup S t[2]; t[0].a = in[i]; t[0].b = 3.0f; t[1].a = 1.0f; t[1].b = 2.0f;
  tg(t[0], t[0].a); out[0] = t[0].b; tg(t[ix[0]], t[1].a); out[1] = t[1].b;
  out[2] = 1.0f; dv(out[2], out[ix[0] + 1]);
  q[0].a = 1.0f; q[0].b = 1.0f; ds(q[0], q[0].a); out[3] = q[0].b;
  H h; h.a = 1.0h; h.b = 2.0h; h.c = 10; h.d = short2(0); h.e = true;
  nar(h, h.a, h.c, h.e); out[4] = h.a; out[5] = h.b; out[6] = h.c; out[7] = h.d.x; out[8] = h.e ? 1.0f : 0.0f;
  float2x2 m = float2x2(1.0f); mx(m, m[0]); out[9] = m[1].x; out[10] = m[0].y;
  float3 v = float3(1.0f, 2.0f, 3.0f); ve(v, v.x); out[11] = v.y;
}
"""
SPACES_VALUES = [10, 5, 6, 4, 4, 4, 4, 4, 0, 4, 1, 1]

# Bytes, which HLSL output refused.
BYTES = (
    _HEADER
    + """
void change(thread char& first, const thread char& other) { first += 1; first += other; }
void order(thread uchar& a, thread uchar& b) { if (b < a) { uchar t = a; a = b; b = t; } }
"""
    + _KERNEL
    + """
  char values[2] = { char(1), char(-2) };
  change(values[i], values[0]);
  out[0] = values[0]; out[1] = values[1];
  uchar keys[4] = { uchar(200), uchar(3), uchar(2), uchar(1) };
  for (int j = 0; j < 3; j++) { order(keys[j], keys[i + 2]); }
  out[2] = keys[0]; out[3] = keys[1]; out[4] = keys[2]; out[5] = keys[3];
}
"""
)
BYTES_VALUES = [4, -2, 2, 3, 200, 1]

# Elements of arrays of several lengths, for which one function was made.
LENGTHS = (
    _HEADER
    + """
void add(thread float& a, thread float& b) { a += 1.0f; b += a; }
"""
    + _KERNEL
    + """
  float two[2] = { 1.0f, 2.0f };
  float four[4] = { 3.0f, 4.0f, 5.0f, in[i] };
  add(two[ix[0]], two[ix[1]]);
  add(four[ix[1] + 2], four[ix[2] + 2]);
  out[0] = two[0]; out[1] = two[1]; out[2] = four[2]; out[3] = four[3];
}
"""
)
LENGTHS_VALUES = [1, 6, 5, 12]

CASES = {
    "members": (MEMBERS, MEMBERS_VALUES),
    "methods": (METHODS, METHODS_VALUES),
    "indices": (INDICES, INDICES_VALUES),
    "pointers": (POINTERS, POINTERS_VALUES),
    "nested": (NESTED, NESTED_VALUES),
    "spaces": (SPACES, SPACES_VALUES),
    "bytes": (BYTES, BYTES_VALUES),
    "lengths": (LENGTHS, LENGTHS_VALUES),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_parts_of_one_variable_keep_every_write(tmp_path, case, target):
    source, expected = CASES[case]
    buffers = [("f", INPUT), ("f", [0.0] * len(expected)), ("i", [1] * 64)]
    if case == "spaces":
        buffers.append(("f", [0.0] * 8))
    values = kernel_values(tmp_path, source, target, buffers, 1)
    written = next(list(v) for v in values if len(v) == len(expected))
    assert written == expected


CALL = _HEADER + """
struct S { float a; float b; float v[4]; };
void grow(thread S& s, thread float& x) { x += 2.0f; s.b += s.a; }
void add(thread float& x, thread float& y) { x += 1.0f; y += x; }
void exchange(thread float& x, thread float& y) { float t = x; x = y; y = t; }
float total(const thread S& s, const thread float& x) { return s.a + x; }
kernel void run(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  S s = {}; S t = {};
  out[0] = s.b;
  STATEMENT;
  out[1] = s.b + t.b;
}
"""


def _written(tmp_path, statement, target):
    path = tmp_path / "k.metal"
    path.write_text(CALL.replace("STATEMENT", statement))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "wgsl"])
def test_the_function_gets_the_variable_once(tmp_path, target):
    code = _written(tmp_path, "grow(s, s.a)", target)
    assert re.search(r" grow_overlapping\(&?s\);", code)


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
@pytest.mark.parametrize(
    "statement",
    [
        "grow(s, t.a)",
        "add(s.a, s.b)",
        "add(s.v[0], s.v[1])",
        "add(s.v[i], s.v[i + 1])",
        "exchange(s.v[i], s.v[2])",
        "out[2] = total(s, s.a)",
    ],
)
def test_calls_whose_copies_are_right_stay_as_they_are(tmp_path, target, statement):
    code = _written(tmp_path, statement, target)
    assert "overlapping" not in code
    assert re.search(r" (grow|add|exchange|total)\(s\b", code)


@pytest.mark.parametrize("target", ["metal", "cuda", "opencl"])
def test_languages_with_references_or_pointers_keep_the_call(tmp_path, target):
    assert "overlapping" not in _written(tmp_path, "grow(s, s.a)", target)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_value_result_parameters_of_glsl_copy(tmp_path, target):
    path = tmp_path / "k.comp"
    path.write_text(
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer B { float o[]; };\n"
        "struct S { float a; float b; };\n"
        "void grow(inout S s, inout float x) { x += 2.0; s.b += s.a; }\n"
        "void main() { S s = S(1.0, 2.0); grow(s, s.a); o[0] = s.b; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "overlapping" not in code


def test_overlapping_helpers_reserve_program_names_in_one_walk(tmp_path, monkeypatch):
    from crosstl.translator.semantics import declaration_scopes
    from crosstl.translator.semantics.passes import expressions

    share = expressions.share_overlapping_references
    names = declaration_scopes._names
    scans = []

    def tracked(program, target):
        def count(node, *, reads, declarations):
            if node is program:
                scans.append((reads, declarations))
            return names(node, reads=reads, declarations=declarations)

        with monkeypatch.context() as patch:
            patch.setattr(declaration_scopes, "_names", count)
            return share(program, target)

    monkeypatch.setattr(expressions, "share_overlapping_references", tracked)
    code = _written(tmp_path, "grow(s, s.a); grow(s, s.b); grow(s, s.v[i])", "directx")
    assert len(set(re.findall(r"void (grow_overlapping\w*)\(", code))) == 3
    assert scans == [(True, True)]
