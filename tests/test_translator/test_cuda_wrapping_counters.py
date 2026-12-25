"""``atomicInc`` and ``atomicDec`` of CUDA and HIP, and atomics in functions that several memories reach."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

COUNTERS = """
__device__ unsigned int next(unsigned int* cell) { return atomicInc(cell, 2u); }
__global__ void k(unsigned int* o) {
  __shared__ unsigned int s[2];
  s[0] = 0; s[1] = 9;
  atomicInc(&o[0], 3u);
  atomicDec(o + 1, 3u);
  next(&o[2]);
  if (blockIdx.x == 0) {
    next(s); next(s);
    o[3] = next(s) * 10 + s[0];
    o[4] = atomicDec(&s[1], 5u) * 10 + s[1];
  }
}
"""
MEMORIES = """
__device__ int touch(unsigned int* h, float* f, int* s, int d) {
  atomicAdd(h + d, 1u);
  atomicAdd(&f[d], 1.5f);
  atomicExch(f, 2.0f);
  int old = atomicCAS(&s[1], 3, 4);
  atomicMax(s, old);
  atomicInc(h, 7u);
  return old;
}
__global__ void k(unsigned int* o, float* f, int* s) {
  __shared__ unsigned int h[4];
  __shared__ float g[4];
  __shared__ int t[4];
  h[0] = 0; t[0] = 1; t[1] = 3; g[1] = 0;
  o[2] = touch(h, g, t, 1);
  touch(o, f, s, 1);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_counters_start_again_at_their_limit(tmp_path, suffix, target):
    buffers = [("I", [0, 1, 1, 0, 0])]
    (values,) = kernel_values(tmp_path, COUNTERS, target, buffers, 6, suffix=suffix)
    # Six steps each: 1 2 3 0 1 2, then 0 3 2 1 0 3, and 2 0 1 2 0 1.
    assert values == [2, 3, 1, 20, 95]


@pytest.mark.parametrize("target", ["metal", "opencl", "rust", "mojo", "cuda", "hip"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("source", [COUNTERS, MEMORIES], ids=["counters", "memories"])
def test_atomics_in_functions_translate(tmp_path, source, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "opencl":
        assert "(volatile atomic_uint*)object" in code
        if validators.available("opencl"):
            result = validators.validate("opencl", code)
            assert getattr(result, "ok", result), result
