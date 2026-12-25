"""``NULL`` in CUDA, HIP and OpenCL C sources, and null pointers in the languages whose pointers name their memory."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

CUDA = """
__device__ float first(const float* p) { return p == NULL ? 7.0f : p[0]; }
__device__ int count(const float* p, const float* q) { return (p ? 1 : 0) + (!q ? 10 : 20); }
__global__ void k(float* out, const float* in) {
  int i = blockIdx.x;
  float v = 2;
  float* q = NULL;
  const float* r = i > 1 ? in + i : NULL;
  if (i > 0) q = &v;
  out[i] = first(NULL) * 1000 + first(in) * 100 + first(r) + (q != NULL ? *q : 0.5f) + count(NULL, q);
}
"""

OPENCL = """
float first(const __private float* p) { return p == NULL ? 7.0f : p[0]; }
int count(const __private float* p, const __private float* q) { return (p ? 1 : 0) + (!q ? 10 : 20); }
__kernel void k(__global float* out, __global const float* in) {
  size_t i = get_global_id(0);
  float v = 2;
  __private float* q = NULL;
  __global const float* r = i > 1 ? in + i : NULL;
  if (i > 0) q = &v;
  out[i] = first(NULL) * 1000 + in[0] * 100 + (r ? *r : 7.0f) + (q != NULL ? *q : 0.5f) + count(NULL, q);
}
"""

SOURCES = {".cu": CUDA, ".hip": CUDA, ".cl": OPENCL}
DATA = [3.0, 4.0, 5.0, 6.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_a_null_pointer_is_told_from_the_others(tmp_path, suffix, target):
    buffers = [("f", [0.0] * 4), ("f", DATA)]
    expected = [
        7300 + (DATA[i] if i > 1 else 7) + (2 if i else 0.5) + (20 if i else 10)
        for i in range(4)
    ]
    values = kernel_values(tmp_path, SOURCES[suffix], target, buffers, 4, suffix)
    assert values[0] == expected


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl", "rust"])
@pytest.mark.parametrize("suffix", SOURCES)
def test_other_languages_have_a_null_pointer(tmp_path, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCES[suffix])
    code = crosstl.translate(str(path), backend=target)
    if target != "rust":
        assert ("NULL" if target == "opencl" else "nullptr") in code
    if target != "hip" and validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log + code
