"""Null pointers in Mojo output, whose pointers have no null value and no truth value."""

import pytest

import crosstl
from tools.coverage import validators

METAL = """
struct N { float v; };
static float get(thread const float* p, float d) { return p ? *p : d; }
static bool none(thread float* p) { return p == nullptr; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = 3.0f, w = 5; thread float* p = nullptr; thread N* q = nullptr; N n = {7};
  if (i > 1) p = &v; if (i > 2) q = &n;
  out[i] = get(p, 1) + (q == nullptr ? 10 : q->v) + get(nullptr, 100) + (none(p) ? 1000 : 0) + (p != nullptr && q != nullptr ? 1 : 2);
  p = nullptr; thread float* r = i & 1 ? &w : nullptr; if (r != nullptr) out[i] += *r; while (p) { p = nullptr; }
}
"""

CUDA = """
struct P { float* data; int n; };
__device__ float last(const float* a, int n, float* extra) { if (extra) *extra = a[n - 1]; return a[0]; }
__device__ const float* pick(const float* a, int i) { if (i > 2) return nullptr; return a + i; }
__global__ void k(const float* a, float* out) {
  int i = threadIdx.x; float e = 0; const float* q = i ? a : nullptr; float* z = 0;
  out[i] = last(a, 4, nullptr) + last(a, 4, &e) + e; const float* r = pick(a, i); if (r && q) out[i] += *r; if (!z || z == NULL) out[i] += 1;
}
"""

NULL = "UnsafePointer[Float32, MutAnyOrigin].unsafe_dangling()"


@pytest.mark.parametrize("source, suffix", [(METAL, "metal"), (CUDA, "cu")])
def test_null_pointers_have_the_type_of_their_place(tmp_path, source, suffix):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert "nullptr" not in code and "NULL" not in code
    if suffix == "metal":
        assert f"return (p[] if (p != {NULL}) else d)" in code
        assert "q == UnsafePointer[N, MutAnyOrigin].unsafe_dangling()" in code
        assert f"p = {NULL}" in code and f"while (p != {NULL}):" in code
    else:
        assert f"return {NULL}" in code and f"last(a, 4, {NULL})" in code
    if validators.available("mojo"):
        verdict = validators.validate("mojo", code, "compute")
        assert verdict.accepted, verdict.log
