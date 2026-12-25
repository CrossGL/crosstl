"""Arrays in CUDA and HIP: ``std::array``, templates that take an array by reference, and tables of constants.

The expected values are those that clang++ computes for the same source.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

STANDARD = """
#include <array>
template <typename T, size_t N> __device__ T total(const std::array<T, N>& v) {
  T s = 0;
  for (size_t i = 0; i < v.size(); ++i) s += v[i];
  for (T x : v) s += x;
  return s;
}
using Row = std::array<float, 2>;
struct Grid { std::array<Row, 2> rows; int n; };
__device__ Row twice(Row r) { for (auto& x : r) x *= 2; return r; }
__global__ void k(float* o) {
  std::array<float, 3> a = {1, 2, 3};
  std::array<int, 2> b{4, 5};
  a[1] += 1;
  o[0] = total(a);
  o[1] = b[0] + b.size() + a.front() + a.back();
  Grid g = {{{{1, 2}, {3, 4}}}, 2};
  Row r = twice(g.rows[1]);
  o[2] = r[0] + 10 * r.at(1) + 100 * g.rows[1][0];
  auto c = a;
  a.fill(a[2] + 4);
  const float* p = a.data();
  o[3] = p[0] + p[2];
  o[4] = c[0] + c.size();
  o[5] = g.rows.size() * g.rows[0].back() + b.empty();
}
"""
REFERENCES = """
template <typename T, int N> __device__ T total(const T (&v)[N]) { T s = 0; for (int i = 0; i < N; ++i) s += v[i]; return s; }
template <int N> __device__ void fill(float (&v)[N], float x) { for (int i = 0; i < N; ++i) v[i] = x + i; }
template <typename T, int R, int C> __device__ T trace(T (&m)[R][C]) {
  T s = 0; for (int i = 0; i < R && i < C; ++i) s += m[i][i]; return s + R * 10 + C; }
template <typename T, size_t N> __device__ constexpr int count(T (&)[N]) { return N; }
template <int C> __device__ int last(const int (*rows)[C], int r) { return rows[r][C - 1]; }
__global__ void k(float* o) {
  float a[4], b[3];
  fill(a, 1); fill(b, 2);
  int q[2] = {5, 6};
  float m[2][3] = {{1, 2, 3}, {4, 5, 6}};
  int g[2][4] = {{1, 2, 3, 4}, {5, 6, 7, 8}};
  o[0] = total(a); o[1] = total(b); o[2] = total(q); o[3] = trace(m);
  o[4] = count(a) + 10 * count(b); o[5] = last(g, 1);
}
"""
TABLES = """
#define CLAMP(v, l, h) ((v) < (l) ? (l) : (v) > (h) ? (h) : (v))
struct R { float a; int b; };
typedef float Pair[2];
struct Named { Pair p; int n; };
__device__ const int steps[5] = {0, 3, 0, 1, -1};
__device__ static constexpr int kN = 7;
const __device__ R table[2] = {{1, 2}, {3, 4}};
__global__ void k(float* o) {
  int i = blockIdx.x;
  o[0] = steps[i + 1] + kN;
  o[1] = table[i + 1].b + table[i].a;
  o[2] = CLAMP(i - 5, 0, 3);
  o[3] = CLAMP(i + 9, 0, 3);
  int rows[2] = {4, 5};
  o[4] = rows[i] < (kN) ? 1 : rows[i + 1] > (kN) ? 2 : 3;
  Named named = {{1, 2}, 3};
  o[5] = named.p[1] + named.n;
}
"""
PROGRAMS = {
    "standard": (STANDARD, [14, 10, 386, 14, 4, 4]),
    "references": (REFERENCES, [10, 9, 11, 29, 34, 8]),
    "tables": (TABLES, [10, 5, 0, 3, 1, 5]),
}


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_arrays_hold_the_values_of_the_host(tmp_path, name, suffix, target):
    source, expected = PROGRAMS[name]
    buffers = [("f", [0.0] * 6)]
    (values,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert values == expected


@pytest.mark.parametrize("target", ["metal", "opencl", "rust", "mojo", "cuda", "hip"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_arrays_translate_without_their_functions(tmp_path, name, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(PROGRAMS[name][0])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert ".size()" not in code and ".fill(" not in code and "std_array" not in code
    assert "Pair p;" not in code and "[2] p;" not in code
