"""Arrays, members and rows of arrays that a function takes as pointers."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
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


VALUES = """
struct P { int n; float v[3]; };
__device__ int element(const int *r, int i) { return r[i]; }
__device__ float drain(float *r, int n) { float s = 0; for (int i = 0; i < n; ++i) { s += r[i]; r[i] = 0; } return s; }
__global__ void k(int *o, float *f) {
  int i = blockIdx.x; int g[2][2] = {{7, 8}, {9, 10}}; P p; p.v[0] = 1; p.v[1] = 2; p.v[2] = 4;
  float s = drain(p.v, 2 + i); f[i] = s * 10 + p.v[0] + p.v[1] + p.v[2]; o[i] = element(g[1], i); }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_a_member_and_a_row_are_passed_as_pointers(tmp_path, suffix, target):
    source = VALUES
    if suffix == ".hip":
        source = "#include <hip/hip_runtime.h>\n" + source
    buffers = [("i", [0, 0]), ("f", [0.0, 0.0])]
    values = kernel_values(tmp_path, source, target, buffers, 2, suffix=suffix)
    assert values == [[9, 10], [34.0, 70.0]]
