"""A write to the variable that a conditional chooses reaches that variable.

The expected values are those of the same source compiled by clang++ and g++.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

PLACES = _HEADER + """
struct F {
  float x;
  uint y;
  float v[3];
  float bump(float d) { x += d; return x; }
  float peek(float d) const { return x * 10 + d; }
};
void grow(thread float& a) { a += 2; }
float raise(thread float& a, float b) { a += b; return a * 2; }
float both(thread float& a, thread float& b) { a += 1; b += 10; return a + b; }
void bump_element(device F& a) { a.x += 3; }
float next(thread float& a) { a += 1; return a; }

kernel void k(device float* z [[buffer(0)]], device F* o [[buffer(1)]],
              uint n [[thread_position_in_grid]]) {
  threadgroup float g[2];
  F a = o[0]; F b = o[1];
  float p = 1, q = 2;
  float t[3] = {1, 2, 3}; float u[3] = {4, 5, 6};
  float3 v = float3(1, 2, 3);
  int i = 0, j = 5;
  bool c = n < 1;
  g[0] = 1; g[1] = 2;
  (c ? p : q) = 4; z[0] = p; z[1] = q;
  (!c ? p : q) += 5; z[2] = p; z[3] = q;
  (c ? a : b).x = 7; z[4] = a.x; z[5] = b.x;
  (c ? t : u)[i++] = 8; z[6] = t[0]; z[7] = i;
  grow(!c ? p : q); z[8] = q;
  z[9] = (c ? a : b).bump(3) + (!c ? a : b).peek(1);
  z[10] = raise(c ? v.x : v.y, 5); z[11] = v.x;
  z[12] = both(c ? p : q, !c ? p : q); z[13] = p; z[14] = q;
  (c ? i : j)++; z[15] = i; z[16] = j;
  z[17] = (c ? i : j)-- * 2; z[18] = i;
  {
    thread F& r = c ? a : b;
    r.x = 1; r.v[1] = 9; c = false; r.y = 6; r.x += 0.5;
    z[19] = a.x; z[20] = a.y; z[21] = a.v[1]; z[22] = b.x;
  }
  c = n < 1;
  {
    int m = 1;
    thread float& r = c ? t[m++] : u[m];
    m = 0; r = 20; z[23] = t[1]; z[24] = m;
  }
  { const thread F& r = c ? a : b; a.x = 30; z[25] = r.x; }
  { thread const float& r = c ? p * 2 : q; p = 0; z[26] = r; }
  (c ? o[2] : o[3]).x = 5; (c ? o[2].x : o[3].x) += 1; z[27] = o[2].x;
  bump_element(!c ? o[2] : o[3]); z[28] = o[3].x;
  { device F& r = c ? o[0] : o[1]; r.y = 77; z[29] = o[0].y; }
  (c ? g[0] : g[1]) = 12; z[30] = g[0] + g[1];
  z[31] = (c ? (n > 5 ? p : q) : t[0]) = 3; z[32] = q;
  for (int e = 0; e < 3; (c ? e : i)++) { z[33] = e; }
  z[34] = (c ? a : b).peek(next((c ? a : b).x));
  z[35] = (c ? p = 6 : q);
  thread float* s = &(c ? p : q);
  *s = 3; z[36] = p;
  F last = c ? b : a;
  z[37] = (c ? last : a).v[n + 1]; z[38] = (n > 2 ? b : c ? a : b).x;
  while ((c ? i : j)++ < 4) { z[39] = i; }
}
"""
# fmt: off
PLACES_VALUES = [
    4, 2, 4, 7, 7, 2, 8, 1, 9, 31, 12, 6, 24, 5, 19, 2, 5, 4, 1, 1.5,
    6, 9, 2, 20, 0, 30, 10, 6, 7, 77, 14, 3, 3, 2, 341, 6, 3, 0, 31, 4,
]
# fmt: on
MORE_PLACES = _HEADER + """
struct F { float x; uint y; float2 v; float4x4 m; };
struct Pair {
  F a; F b;
  void set(bool c, float v) thread { (c ? a : b).x = v; }
};
void add(thread F& f, float v) { f.x += v; f.v.y = v; }
template <typename T> void exchange(thread T& a, thread T& b) { T t = a; a = b; b = t; }
int step(thread int& c) { c++; return c; }

kernel void k(device float* z [[buffer(0)]], device F* o [[buffer(1)]],
              constant F& u [[buffer(2)]], uint n [[thread_position_in_grid]]) {
  Pair s; s.a = o[0]; s.b = o[1];
  bool c = n < 1; float p = 4, q = 2; float2 w = float2(3, 4); int i = 0;
  (c ? s.a : s.b).v.x = 5; z[0] = s.a.v.x; (c ? s.a : s.b).v = w; z[1] = s.a.v.y;
  (c ? w.x : p) *= 3; z[2] = w.x; (c ? s.a.v : w)[1] = 11; z[3] = s.a.v.y;
  add(c ? s.a : s.b, 2); z[4] = s.a.x; z[5] = s.a.v.y;
  exchange(c ? p : q, c ? q : p); z[6] = p; z[7] = q;
  s.set(!c, 21); z[8] = s.b.x;
  int two = step(i); z[9] = (step(i) > 0 ? p : q) = two; z[10] = i; z[11] = p;
  if ((c ? p : q)++ > 0) { z[12] = p; }
  float r = 0; for (int e = 0; e < 4; e++) { ((e & 1) ? r : q) += e; } z[13] = r; z[14] = q;
  s.a = c ? s.b : s.a; z[15] = s.a.x; (c ? s.a : s.b) = o[1]; z[16] = s.a.x;
  z[17] = (c ? u : o[0]).x; z[18] = (c ? u.v : w).y;
  switch (n) { case 0: (c ? p : q) = 33; break; default: q = 1; } z[19] = p;
  int a[2][2] = {{1, 2}, {3, 4}}; int b[2][2] = {{5, 6}, {7, 8}};
  (c ? a : b)[1][0] = 50; z[20] = a[1][0]; z[21] = (c ? a[1] : b[0])[0];
  c && ((c ? p : q) = 44) > 1; z[22] = p;
  const float k1 = c ? p : q; const thread float& k2 = c ? p : q; p = 1; z[23] = k1; z[24] = k2;
  z[25] = (c ? s.a : s.b).m[1][2]; (c ? s.a : s.b).m[1][2] = 3; z[26] = s.a.m[1][2];
  z[27] = min((c ? p : q), 5.0f);
  auto grow = [&](float v) { (c ? p : q) += v; }; grow(2); z[28] = p;
  auto keep = [&](float v) { thread float& t = q; t += v; }; keep(3); z[29] = q;
  auto both = [&](float v) { add(c ? s.a : s.b, v); thread F& t = c ? s.b : s.a; t.x = v; };
  both(4); z[30] = s.a.x; z[31] = s.b.x;
}
"""
# fmt: off
MORE_PLACES_VALUES = [
    5, 4, 9, 11, 3, 2, 2, 4, 21, 1, 2, 1, 2, 4, 6, 21,
    2, 77, 78, 33, 50, 50, 44, 44, 1, 0, 3, 1, 3, 9, 6, 4,
]
# fmt: on

POINTERS = _HEADER + """
struct F { float x; float y; };
void increment(thread float* p) { *p += 1; }
void increment_second(device float* p) { p[1] += 1; }
kernel void k(device float* z [[buffer(0)]], uint n [[thread_position_in_grid]]) {
  bool c = n < 1; float p = 1, q = 2; F a = {1, 2}; F b = {3, 4};
  *(c ? &p : &q) = 4; z[0] = p; z[1] = q;
  thread F* s = &a; thread F* t = &b; (c ? s : t)->x = 9; z[2] = a.x; z[3] = b.x;
  increment(c ? &p : &q); z[4] = p; increment(&(c ? p : q)); z[5] = p;
  increment_second(c ? z + 8 : z + 10); increment_second(&(c ? z[10] : z[12]));
}
"""
POINTERS_VALUES = [4, 2, 9, 3, 5, 6, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0]

# The structures of ``o``: only ``x`` is set.
_ELEMENTS = [value for x in range(1, 5) for value in (x, 0, 0, 0, 0)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_writes_reach_the_chosen_variable(tmp_path, target):
    buffers = [("f", [0] * 40), ("f", _ELEMENTS)]
    values, _elements = kernel_values(tmp_path, PLACES, target, buffers, 1)
    assert list(values) == PLACES_VALUES


def _element(x, second=0):
    """A structure ``F`` of ``MORE_PLACES`` with these values of ``x`` and ``v.y``."""
    return [x, 0, 0, second, *[0] * 16]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_more_places(tmp_path, target):
    buffers = [
        ("f", [0] * 32),
        ("f", _element(1) + _element(2)),
        ("f", _element(77, 78)),
    ]
    values = kernel_values(tmp_path, MORE_PLACES, target, buffers, 1)[0]
    assert list(values) == MORE_PLACES_VALUES


# Slang has no pointers to local variables, and rust-gpu output passes no pointers into buffers.
@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl"])
def test_pointers_to_the_chosen_variable(tmp_path, target):
    (values,) = kernel_values(tmp_path, POINTERS, target, [("f", [0] * 16)], 1)
    assert list(values) == POINTERS_VALUES


def _translated(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    text = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", text)


def _kernel(body):
    return f"{_HEADER}kernel void k(device float* o [[buffer(0)]], uint n [[thread_position_in_grid]]) {{ {body} }}"


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "opencl"])
def test_a_statement_writes_in_two_branches(tmp_path, target):
    source = _kernel("float p = 1, q = 2; (n < 1 ? p : q) = o[3]; o[0] = p; o[1] = q;")
    text = _translated(tmp_path, source, target)
    assert re.search(r"if \(\(?n < .*?\{ p = .*?\} else \{ q = ", text)


@pytest.mark.parametrize("target", ["metal", "cuda", "hip"])
def test_cpp_targets_keep_the_conditional(tmp_path, target):
    source = _kernel("float p = 1, q = 2; (n < 1 ? p : q) = 4; o[0] = p; o[1] = q;")
    text = _translated(tmp_path, source, target)
    assert re.search(r"\? p : q\)+ = ", text) and "else" not in text


def test_a_conditional_between_values_stays_one(tmp_path):
    source = _kernel(
        "int p = o[1], q = o[2]; const thread int& r = n < 1 ? p : q; o[0] = r + (n < 2 ? p : q);"
    )
    text = _translated(tmp_path, source, "opengl").split("void main")[-1]
    assert text.count("?") == 2 and "else" not in text


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl", "slang"])
def test_cuda_sources(tmp_path, target):
    source = """
__global__ void k(float* o, int n) {
  float p = 1, q = 2;
  (n < 1 ? p : q) = 4;
  float& r = n < 2 ? p : q;
  r += 3;
  o[0] = p; o[1] = q;
}
"""
    text = _translated(tmp_path, source, target, ".cu")
    if target != "vulkan":
        assert len(re.findall(r"\} else \{ q (?:\+= |= )", text)) == 2
