"""``a < b && c[a] > d`` in CUDA, HIP and OpenCL C is a comparison, and ``max<int>(a, b)`` a template call."""

from __future__ import annotations

import pytest

import crosstl

CUDA = """extern "C" __global__ void k(int* o, const int* a, int n) {
  int i = threadIdx.x;
  int best = 0;
  if (i < n && a[i] > a[i + n]) { best = 1; }
  while (best < n && a[best] > (3)) { ++best; }
  bool both = i < best & n > (i);
  o[i] = both ? best : 0;
}
"""
OPENCL = """__kernel void k(__global int* o, __global const int* a, int n) {
  int i = get_global_id(0);
  int best = 0;
  if (i < n && a[i] > a[i + n]) { best = 1; }
  while (best < n && a[best] > (3)) { ++best; }
  bool both = i < best & n > (i);
  o[i] = both ? best : 0;
}
"""


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    return "".join(code.split())


@pytest.mark.parametrize(
    "source, suffix", [(CUDA, "cu"), (CUDA, "hip"), (OPENCL, "cl")]
)
def test_comparisons_of_variables_are_not_template_arguments(tmp_path, source, suffix):
    code = _translate(tmp_path, source, suffix)
    assert "None" not in code
    assert "a[i]>a[(i+n)]" in code or "a[i]>a[i+n]" in code
    assert "a[best]>" in code
    assert "i<best" in code and "n>" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_template_calls_keep_their_arguments(tmp_path, suffix):
    source = """template <typename T> __device__ T larger(T a, T b) { return a < b ? b : a; }
extern "C" __global__ void k(int* o, int n) {
  int count = n;
  o[0] = larger<int>(count, 3);
  if (count < larger<int>(n, 2)) { o[1] = 1; }
}
"""
    code = _translate(tmp_path, source, suffix)
    assert "larger" in code and "count<" in code
    assert "None" not in code
