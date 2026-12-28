"""``atomicAdd`` on ``__half`` and ``__nv_bfloat16``, which only CUDA declares.

The other targets exchange the 32-bit word around the element, so the neighbour in the word must keep its value.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SOURCE = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ void add(REAL* sums, int at, REAL value) { atomicAdd(sums + at, value); }

__global__ void k(const float* in, REAL* sums, float* out) {
  int i = threadIdx.x;
  REAL value = TO_REAL(in[i]);
  REAL old = atomicAdd(&sums[i % 3], value);
  add(sums, 3, value);
  __syncthreads();
  out[i] = i < 4 ? TO_FLOAT(sums[i]) : TO_FLOAT(old) >= 0.0f ? 1.0f : -1.0f;
}
"""
TYPES = {
    "half": ("__half", "__float2half", "__half2float"),
    "bfloat16": ("__nv_bfloat16", "__float2bfloat16", "__bfloat162float"),
}
VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}


def _source(kind):
    real, encode, decode = TYPES[kind]
    source = SOURCE.replace("TO_REAL", encode).replace("TO_FLOAT", decode)
    return source.replace("REAL", real)


@pytest.mark.parametrize("kind", sorted(TYPES))
@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_every_addition_counts(tmp_path, target, kind):
    values = [0.5 * (i % 4) for i in range(32)]
    result = kernel_values(
        tmp_path,
        _source(kind),
        target,
        [("f", values), ("I", [0] * 4), ("f", [0.0] * 32)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [32, 1, 1]},
    )
    sums = [sum(values[lane::3]) for lane in range(3)] + [sum(values)]
    assert result[2] == sums + [1.0] * 28


@pytest.mark.parametrize("kind", sorted(TYPES))
@pytest.mark.parametrize(
    "target", ("metal", "directx", "opencl", "mojo", "cuda", "hip")
)
def test_the_output_compiles(tmp_path, target, kind):
    path = tmp_path / "add.cu"
    path.write_text(_source(kind), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert ("atomicAdd(" in code) == (target == "cuda" and kind == "half")
    language = VALIDATORS[target] if target in VALIDATORS else target
    if validators.available(language, target):
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log


@pytest.mark.parametrize("target", ("metal", "hip", "opencl"))
def test_an_address_that_may_be_in_the_middle_of_a_word_is_refused(tmp_path, target):
    path = tmp_path / "add.cu"
    source = _source("half").replace("add(sums, 3", "add(sums + 1, 2")
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="atomicAdd"):
        crosstl.translate(str(path), backend=target, format_output=False)


SEVERAL = """
#include <cuda_fp16.h>
#include <cuda_bf16.h>
__global__ void a(const __half* in, __half* out) {
  atomicAdd(out + threadIdx.x % 3, in[threadIdx.x]);
}
__global__ void b(const __nv_bfloat16* in, __nv_bfloat16* out) {
  atomicAdd(out + threadIdx.x % 3, in[threadIdx.x]);
}
__global__ void c(const unsigned* in, unsigned* out) {
  atomicAdd(out + threadIdx.x % 3, in[threadIdx.x]);
}
"""
DOUBLE = """
__global__ void d(const double* in, double* out) {
  atomicAdd(out + threadIdx.x % 3, in[threadIdx.x]);
}
"""


@pytest.mark.parametrize(
    "target",
    "metal directx vulkan wgsl slang rust mojo opencl cuda hip".split(),
)
def test_kernels_may_name_their_buffers_alike(tmp_path, target):
    source = SEVERAL + (DOUBLE if target in ("cuda", "hip") else "")
    path = tmp_path / "add.cu"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = VALIDATORS[target] if target in VALIDATORS else target
    if validators.available(language, target):
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log
