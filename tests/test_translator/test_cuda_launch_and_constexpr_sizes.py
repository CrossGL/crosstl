"""Arrays that CUDA and HIP size at the launch or by a ``constexpr`` function, and templates that take pointers."""

from __future__ import annotations

import re

import pytest

import crosstl
from tools.coverage import validators

LAUNCH_SIZED = """template <typename T> __device__ void swap_in(T* v, int i) {
  extern __shared__ T held[];
  held[i] = v[i];
  __syncthreads();
  v[i] = held[i ^ 1];
}
extern "C" __global__ void k(float* o, int* p, int n) {
  extern __shared__ signed char base[];
  float* rows = (float*)base;
  rows[threadIdx.x] = o[threadIdx.x];
  __syncthreads();
  o[threadIdx.x] = rows[threadIdx.x] + n;
  swap_in(p, threadIdx.x);
}
"""
CONSTEXPR = """constexpr __device__ int warps(int n) { return (n <= 4) ? 4 : 2; }
static constexpr __device__ int rows(int n) {
  const int one = 1;
  if (n == 1) { return one; } else if (n == 2) return 3;
  return 2;
}
template <int N> __device__ float sum(const float* a) {
  constexpr int r = rows(N);
  float t[N][r] = {{0.0f}};
  for (int i = 0; i < r; ++i) t[0][i] = a[i];
  return t[0][r - 1];
}
extern "C" __global__ void k(float* o, const float* a) {
  constexpr int w = warps(1);
  __shared__ float s[(w - 1) > 0 ? (w - 1) : 1][rows(2)];
  s[0][1] = sum<1>(a);
  o[0] = s[0][1] + sum<3>(a);
}
"""


def _translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _accepted(target, code):
    name = {"directx": "hlsl"}.get(target, target)
    if validators.available(name):
        verdict = validators.validate(name, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_shared_memory_keeps_the_size_of_the_launch(tmp_path, target, suffix):
    code = _translate(tmp_path, LAUNCH_SIZED, target, suffix)
    assert re.search(r"extern __shared__ (signed )?char base\[\];", code)
    assert re.search(r"extern __shared__ (int|i32) held\[\];", code)
    _accepted(target, code)


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "rust", "mojo"])
def test_other_targets_refuse_the_unknown_size(tmp_path, target):
    with pytest.raises(ValueError, match="unsized array '(base|held)'"):
        _translate(tmp_path, LAUNCH_SIZED, target)


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "metal", "directx", "wgsl", "rust", "mojo"]
)
def test_constexpr_functions_size_arrays(tmp_path, target):
    code = _translate(tmp_path, CONSTEXPR, target)
    if target in ("cuda", "hip"):
        assert "float s[3][3]" in code
        assert "float t[1][1]" in code and "float t[3][2]" in code
    _accepted(target, code)


def test_a_constexpr_function_with_a_loop_is_refused(tmp_path):
    source = """constexpr __device__ int halve(int n) { while (n > 2) { n /= 2; } return n; }
extern "C" __global__ void k(float* o) { float t[halve(9)]; t[0] = 1.0f; o[0] = t[0]; }
"""
    with pytest.raises(ValueError, match="array extent"):
        _translate(tmp_path, source, "cuda")


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "directx", "mojo"])
def test_a_template_takes_its_type_from_a_buffer_pointer(tmp_path, target):
    source = """template <typename T> __device__ void swap_in(T* v, int i) { v[i] = v[i ^ 1]; }
extern "C" __global__ void k(float* o, int* p, int n) { swap_in(p, n); swap_in(o, n); }
"""
    _accepted(target, _translate(tmp_path, source, target))


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_members_and_elements_of_a_dereferenced_pointer(tmp_path, target):
    source = """struct P { half2 ds; int n; };
extern "C" __global__ void k(float* o, const P* p, const int2* q) {
  const half2* s = &p[threadIdx.x].ds;
  const int2* r = &q[1];
  __shared__ half2 held[4];
  held[threadIdx.x] = *s;
  o[0] = __half2float(__low2half(*s)) + (float)(*r).x + (float)r->y;
}
"""
    code = _translate(tmp_path, source, target)
    assert "(*r).x" in code and "(*s).x" in code
    _accepted(target, code)


@pytest.mark.parametrize("target", ["cuda", "hip", "wgsl"])
def test_template_arguments_name_constants_and_templates(tmp_path, target):
    source = """typedef void (*load_t)(int* to, int at);
template <int rows> __device__ void load_twice(int* to, int at) { to[at % rows] = 2 * at; }
template <int cols, int rows, load_t load> __device__ int run(int at) {
  int t[rows][cols / 2] = {{0}};
  load(t[0], at);
  return t[0][0] + rows;
}
extern "C" __global__ void k(int* o) {
  const int cols = 8;
  const int rows = cols / 2;
  o[threadIdx.x] = run<cols, rows, load_twice<rows>>(threadIdx.x);
}
"""
    code = _translate(tmp_path, source, target)
    assert "run_8_4_load_twice_4" in code
    _accepted(target, code)
