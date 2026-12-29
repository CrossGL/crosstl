"""Lambdas, small matrices and 16-lane vectors, as MLX's gated delta kernels combine them."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"

PRODUCTS = HEAD + """
struct Pair {
  float v[2];
  const thread float& at(short i) const { return v[i]; }
  thread float& at(short i) { return v[i]; }
};
Pair operator*(const thread Pair& a, const thread Pair& b) {
  Pair r; for (short i = 0; i < 2; i++) { r.at(i) = a.at(i) * b.at(i); } return r;
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  Pair q, p;
  for (short j = 0; j < 2; j++) { q.at(j) = s[j]; p.at(j) = s[j + 2]; }
  Pair r = q * p;
  Pair t = q * r;
  d[0] = r.at(0); d[1] = r.at(1); d[2] = t.at(1) + p.at(0);
}
"""

# ``Int<1>`` names a class with a constant in the namespace of a structure that is no template.
STEPS = HEAD + """
namespace lib { namespace steel {
template <typename T, T v> struct integral_constant {
  static constexpr constant T value = v; using value_type = T; using type = integral_constant;
  constexpr operator value_type() const thread noexcept { return value; }
};
template <int val> using Int = integral_constant<int, val>;
struct Rows {
  template <typename T, typename P, typename Y, typename O = Int<0>>
  static constexpr void load(thread vec<T, 4>& to, P from, short pitch, Y step, short rows, O first = {}) {
    for (short i = 0; i < 4; i++) {
      const auto row = first + i;
      if (row >= rows) { to[i] = 0; }
      else if constexpr (is_same_v<Y, Int<1>>) { to[i] = T(from[row * pitch]); }
      else { to[i] = T(from[row * pitch + step]) + 100; }
    }
  }
};
template <typename T> struct Tile {
  vec<T, 4> v[2];
  template <typename U> void load(const device U* from, const short rows) thread {
    Rows::load(v[0], from, 1, Int<1>{}, rows);
    Rows::load(v[1], from, 1, Int<2>{}, rows, integral_constant<int, 1>{});
  }
};
}}
"""

PLAIN_MEMBERS = STEPS + """
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  lib::steel::Tile<float> tile; tile.load(s, 3);
  for (short k = 0; k < 4; k++) { d[k] = tile.v[0][k] + 10 * tile.v[1][k]; }
}
"""

NESTED = STEPS + """
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  lib::steel::Tile<float> tile;
  auto chunk = [&](const short rows, auto last) __attribute__((always_inline)) {
    constexpr bool is_last = decltype(last)::value;
    auto load = [&](thread auto& to, auto from) { if constexpr (is_last) { to.load(from, rows); } else { to.load(from, 4); } };
    load(tile, s);
    for (short k = 0; k < 4; k++) { d[k + (is_last ? 4 : 0)] = tile.v[0][k] + 10 * tile.v[1][k]; }
  };
  chunk(4, metal::false_type{}); chunk(2, metal::true_type{});
}
"""

QUALIFIED = HEAD + """
namespace lib { namespace steel {
struct Frag { template <typename U> using frag_t = typename metal::vec<U, 8>; static constant constexpr const short kN = 8; };
template <typename T> struct Tile {
  using elem_type = T; using frag_type = typename Frag::template frag_t<T>;
  frag_type v[1];
  thread frag_type& at(short i) { return v[i]; }
};
template <typename C, typename A, bool square = false>
static constexpr void mma(thread Frag::frag_t<C>& c, const thread Frag::frag_t<A>& a, const thread Frag::frag_t<A>& b) {
  for (short i = 0; i < Frag::kN; i++) { c[i] += square ? C(a[i] * a[i]) : a[i] + b[i]; }
}
}}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  lib::steel::Tile<float> A, B;
  for (short i = 0; i < 8; i++) { A.at(0)[i] = s[i]; B.at(0)[i] = 1; }
  ::lib::steel::mma<typename decltype(B)::elem_type, typename decltype(A)::elem_type>(B.at(0), A.at(0), A.at(0));
  lib::steel::mma<typename decltype(B)::elem_type, typename decltype(A)::elem_type, true>(B.at(0), A.at(0), A.at(0));
  for (short i = 0; i < 8; i++) { d[i] = B.at(0)[i]; }
}
"""

# The lanes of 16-lane vectors through a pointer to the first one.
LANES = HEAD + """
template <int Rows> struct Tile {
  typedef vec<float, 16> row_type;
  row_type rows[Rows];
  thread float* lanes() thread { return reinterpret_cast<thread float*>(rows); }
};
inline void scale(thread Tile<2>& tile, thread float* by) {
  for (short i = 0; i < 32; i++) { tile.lanes()[i] *= (i % 3 >= 1) ? 0.f : by[i >> 3]; }
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  Tile<2> tile; float by[4] = {1, 2, 3, 4};
  for (int r = 0; r < 2; r++) { for (int i = 0; i < 16; i++) { tile.lanes()[r * 16 + i] = s[i] + 16 * r; } }
  scale(tile, by);
  tile.lanes()[17] = 5;
  for (int i = 0; i < 32; i++) d[i] = tile.lanes()[i];
}
"""

POINTERS = HEAD + """
inline float total(threadgroup float* values) { return values[0] + values[1]; }
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]],
               uint i [[thread_index_in_threadgroup]]) {
  threadgroup float all[8]; threadgroup float* part = all + i * 2;
  device float* to = d;
  auto fill = [&](int n) { part[0] = s[n]; part[1] = (part)[0] * 2; };
  auto write = [&](int n) { fill(n); to[0] = part[1]; to += 2; };
  for (int n = 0; n < 2; n++) { write(n); }
  d[1] = total(part);
}
"""

SOURCES = {
    "products": (PRODUCTS, [2, 3, 5, 7], [10, 21, 68]),
    "plain-members": (PLAIN_MEMBERS, [1, 2, 3, 4, 5], [1041, 1052, 3, 0]),
    "nested": (
        NESTED,
        [1, 2, 3, 4, 5, 6],
        [1041, 1052, 1063, 4, 1041, 2, 0, 0],
    ),
    "qualified": (QUALIFIED, list(range(8)), [1 + 2 * i + i * i for i in range(8)]),
    "lanes": (
        LANES,
        list(range(1, 17)),
        [5 if i == 17 else 0 if i % 3 else (i + 1) * ((i >> 3) + 1) for i in range(32)],
    ),
    "pointers": (POINTERS, [3, 4], [6, 12, 8]),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", SOURCES)
def test_values(tmp_path, name, target):
    source, values, expected = SOURCES[name]
    buffers = [("f", [float(v) for v in values]), ("f", [0.0] * len(expected))]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert [*written] == expected


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
@pytest.mark.parametrize("name", ["plain-members", "nested", "qualified", "lanes"])
def test_a_selected_kernel_compiles(tmp_path, name, target):
    path = tmp_path / "shader.metal"
    path.write_text(SOURCES[name][0], encoding="utf-8")
    [code] = crosstl.translate_entries(
        str(path), target, ["go"], format_output=False
    ).values()
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}[target]
    if validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict


def test_a_captured_pointer_that_stays_is_passed_by_value(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(POINTERS, encoding="utf-8")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    fill = re.search(r"void fill\w*\(([^)]*)\)", output)[1]
    write = re.search(r"void write\w*\(([^)]*)\)", output)[1]
    assert "part" in fill and "&" not in fill
    assert re.search(r"device float\s*\*\s*thread\s*& to\b", write)
