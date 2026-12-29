"""Tiles behind type names, operators over any tile, and pointers that lambdas move, as MLX's gradient kernels use them."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"

TILE = HEAD + """
namespace lib {
template <typename T, short N> struct Tile {
  static constexpr constant short kN = 4;
  T v[4];
  template <typename U> void load(const device U* from, const int step) thread {
    for (short i = 0; i < kN; i++) { v[i] = T(from[i * step]) * N; }
  }
  template <typename U> void load_rows(const device U* from, const int step, const short rows) thread {
    for (short i = 0; i < kN; i++) { v[i] = i < rows ? T(from[i * step]) * N : 0; }
  }
  thread T* elems() { return v; }
  const thread T* elems() const { return v; }
};
}
typedef lib::Tile<float, 1> One;
typedef lib::Tile<float, 2> Two;
"""

# ``T::kN`` and ``t.elems()`` of ``T = Two`` belong to the structure that ``Two`` names.
NAMED = TILE + """
template <typename T> METAL_FUNC T scaled(const thread T& tile, const thread float* by) {
  T out; for (short i = 0; i < T::kN; i++) { out.elems()[i] = tile.elems()[i] * by[i >> 1]; } return out;
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  One a; Two b; float by[2] = {2, 3};
  auto from = s; auto to = d;
  auto chunk = [&](const short rows, auto last) {
    constexpr bool is_last = decltype(last)::value;
    auto load = [&](thread auto& tile, auto at, int step) {
      if constexpr (is_last) { tile.load_rows(at, step, rows); } else { tile.load(at, step); }
    };
    load(a, from, 1); load(b, from + 1, 1);
    Two c = scaled(b, by); a = scaled(a, by);
    for (short k = 0; k < 4; k++) { to[k] = a.elems()[k] + 10 * c.elems()[k]; }
    auto next = [&](const int n) { from = s + n; to = d + 4 * n; };
    next(1);
  };
  chunk(4, metal::false_type{}); chunk(3, metal::true_type{});
}
"""

# The operators are templates over any structure, and ``-tile`` is an argument of another template.
OPERATORS = TILE + """
template <typename T> METAL_FUNC T operator-(const thread T& a, const thread T& b) {
  T out; for (short i = 0; i < T::kN; i++) { out.elems()[i] = a.elems()[i] - b.elems()[i]; } return out;
}
template <typename T> METAL_FUNC T operator-(const thread T& a) {
  T out; for (short i = 0; i < T::kN; i++) { out.elems()[i] = -a.elems()[i]; } return out;
}
template <typename T> METAL_FUNC T doubled(const thread T& a) {
  T out; for (short i = 0; i < T::kN; i++) { out.elems()[i] = 2 * a.elems()[i]; } return out;
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  One a, b; a.load(s, 1); b.load(s + 1, 2);
  One c = doubled(-b) - a;
  for (short i = 0; i < 4; i++) { d[i] = c.v[i]; }
}
"""

# ``put(out, ...)`` in a lambda deduces from the pointer that the lambda captured by reference.
POINTERS = HEAD + """
template <typename T> void put(device T* to, T value, int at) { to[at] = value; }
template <typename T> void add(T value, device float* to, int at) { to[at] += value; }
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  auto to = d; auto from = s;
  auto chunk = [&](const short n) {
    put(to, from[n], 0); add(from[n], to, 0); put(to + 1, from[n + 1], 0); put(to, 5.0f, 2);
    to += 3; from += 1;
  };
  chunk(0); chunk(1);
}
"""

EIGHT_LANES = HEAD + """
struct Tile { vec<float, 8> rows[2]; };
static Tile negated(const thread Tile& a) {
  Tile r; for (int i = 0; i < 2; i++) { r.rows[i] = -a.rows[i]; } return r;
}
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]]) {
  Tile t; vec<int, 8> n;
  for (int k = 0; k < 8; k++) { t.rows[0][k] = s[k]; t.rows[1][k] = s[k] + 1; n[k] = k; }
  t = negated(t);
  n = ~n;
  vec<float, 8> g = +t.rows[1] - (-t.rows[0]);
  for (int k = 0; k < 8; k++) { d[k] = t.rows[0][k] + 100 * n[k] + g[k]; }
}
"""

SOURCES = {
    "named": (
        NAMED,
        [1, 2, 3, 4, 5, 6, 7],
        [82, 124, 249, 312, 124, 166, 312, 0],
    ),
    "operators": (
        OPERATORS,
        [1, 2, 3, 4, 5, 6, 7, 8],
        [-(2 * (2 + 2 * i) + i + 1) for i in range(4)],
    ),
    "pointers": (POINTERS, [1, 2, 3, 4], [2, 2, 5, 6, 4, 5]),
    "eight-lanes": (
        EIGHT_LANES,
        list(range(1, 9)),
        [-(k + 1) - 100 * (k + 1) + (-(k + 2) + -(k + 1)) for k in range(8)],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", SOURCES)
def test_values(tmp_path, name, target):
    source, values, expected = SOURCES[name]
    buffers = [("f", [float(v) for v in values]), ("f", [0.0] * len(expected))]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert [*written] == expected


# ``sums(tile, ...)`` deduces the tile's type, and the atomic helper is chosen by the type of ``tile.elems()[i]``.
SUMS = (
    TILE.replace(
        "#include <metal_stdlib>", "#include <metal_atomic>\n#include <metal_stdlib>"
    )
    + """
template <typename T> constexpr constant bool native = is_same_v<T, int> || is_same_v<T, uint> || is_same_v<T, float>;
template <typename T, typename = void> struct shared { atomic<uint> val; };
template <typename T> struct shared<T, enable_if_t<native<T>>> { atomic<T> val; };
template <typename T, enable_if_t<native<T>, bool> = true>
METAL_FUNC void add_to(device shared<T>* object, T val, size_t at) {
  atomic_fetch_add_explicit(&(object[at].val), val, memory_order_relaxed);
}
template <typename T, enable_if_t<!native<T>, bool> = true>
METAL_FUNC void add_to(device shared<T>* object, T val, size_t at) {
  atomic_fetch_add_explicit(&(object[at].val), uint(val), memory_order_relaxed);
}
template <int K, bool direct, typename TileT>
METAL_FUNC void sums(thread TileT& tile, threadgroup float* scratch, device shared<float>* out, int first) {
  for (short i = 0; i < K; i++) { scratch[i] = tile.elems()[i]; }
  for (short i = 0; i < TileT::kN; i++) {
    const int at = first + i;
    if (direct) { add_to(out, tile.elems()[i], at); } else { add_to(out, scratch[i], at); }
  }
}
kernel void go(const device float* s [[buffer(0)]], device shared<float>* d [[buffer(1)]]) {
  threadgroup float scratch[4];
  One a; a.load(s, 1);
  auto out = d;
  auto chunk = [&](int n) { sums<4, true>(a, scratch, out, n); sums<4, false>(a, scratch, out, n); out += 1; };
  chunk(0);
}
"""
)

BFLOAT_LIMIT = HEAD + """
kernel void go(const device bfloat* s [[buffer(0)]], device float* d [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  d[i] = metal::fast::log(metal::max(s[i], 1e-6)) + metal::min(s[i], 2.0f);
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
@pytest.mark.parametrize(
    "source", [SUMS, BFLOAT_LIMIT, *(s[0] for s in SOURCES.values())]
)
def test_a_selected_kernel_compiles(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(source, encoding="utf-8")
    [code] = crosstl.translate_entries(
        str(path), target, ["go"], format_output=False
    ).values()
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}[target]
    if validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict


def test_a_bfloat_beside_a_float_takes_the_float_overload(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(BFLOAT_LIMIT, encoding="utf-8")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert re.search(r"max\(float\(s\[i\]\), ", output)
    assert re.search(r"min\(float\(s\[i\]\), ", output)
