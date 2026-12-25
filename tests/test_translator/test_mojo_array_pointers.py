"""Mojo has no conversion from an array to a pointer, so an array that is used as one gives its address."""

import crosstl
from tools.coverage import validators

SOURCE = """
struct P { int n; float v[3]; };
__device__ int element(const int *r, int i) { return r[i]; }
__device__ float drain(float *r, int n) { float s = 0; for (int i = 0; i < n; ++i) { s += r[i]; r[i] = 0; } return s; }
__device__ void swap(int *a, int *b) { int t = *a; *a = *b; *b = t; }
__global__ void k(int *o, float *f) {
  int i = threadIdx.x; int own[3] = {1, 2, 3}; int g[2][2] = {{7, 8}, {9, 10}}; P p; p.v[0] = 1; p.v[1] = 2; p.v[2] = 4;
  swap(&own[0], &own[2]); int *q = own + 1; q[1] = 30; f[i] = drain(p.v, 2) + p.v[2];
  o[i] = element(own, 0) + element(own + 1, 0) + element(g[1], 1) + own[2]; }
"""


def test_arrays_where_pointers_are_wanted(tmp_path):
    path = tmp_path / "program.cu"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert "UnsafePointer(to=own).bitcast[Int32]().as_unsafe_any_origin()" in code
    assert "UnsafePointer(to=p.v).bitcast[Float32]()" in code
    if validators.available("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log
