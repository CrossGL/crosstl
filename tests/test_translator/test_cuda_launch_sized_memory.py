"""``extern __shared__ T name[]`` of CUDA and HIP, which the launch sizes, and pointers of other types into it."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tools.coverage import validators

NEIGHBOURS = """
__global__ void k(float* o, int* p) {
  extern __shared__ float s[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  s[threadIdx.x + 1] = o[i];
  if (threadIdx.x == 0) s[0] = -1.0f;
  __syncthreads();
  o[i] = s[threadIdx.x];
}
"""
# The bytes of the kernel, and what a template reads of them as its own type.
VIEWS = """
template <typename T> __device__ void swap_in(T* v, int i) {
  extern __shared__ T held[];
  held[threadIdx.x] = v[i];
  __syncthreads();
  v[i] = held[threadIdx.x ^ 1];
}
extern "C" __global__ void k(float* o, int* p) {
  extern __shared__ signed char base[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float* rows = (float*)base;
  rows[threadIdx.x] = o[i];
  __syncthreads();
  o[i] = rows[threadIdx.x ^ 1] + 0.5f;
  __syncthreads();
  swap_in(p, i);
}
"""
# An array of the program and one of the kernel, which start at one address.
PROGRAM_SCOPE = """
extern __shared__ float pool[];
__device__ float total(int n) { float s = 0; for (int i = 0; i < n; ++i) s += pool[i]; return s; }
__global__ void k(float* o, int* p) {
  extern __shared__ int counts[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  counts[threadIdx.x] = p[i];
  __syncthreads();
  p[i] = counts[threadIdx.x ^ 1];
  __syncthreads();
  pool[threadIdx.x] = o[i];
  __syncthreads();
  o[i] = total(blockDim.x);
}
"""
FLOATS = [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
INTS = [1, 2, 3, 4, 5, 6, 7, 8]
SWAPPED = [2, 1, 4, 3, 6, 5, 8, 7]
EXPECTED = {
    NEIGHBOURS: ([-1.0, 1.5, 2.5, 3.5, -1.0, 5.5, 6.5, 7.5], INTS),
    VIEWS: ([3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0], SWAPPED),
    PROGRAM_SCOPE: ([12.0] * 4 + [28.0] * 4, SWAPPED),
}
PROGRAMS = pytest.mark.parametrize(
    "source", EXPECTED, ids=["neighbours", "views", "program scope"]
)
SUFFIXES = pytest.mark.parametrize("suffix", [".cu", ".hip"])
BLOCK = {"threadgroup_size": [4, 1, 1]}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@PROGRAMS
@SUFFIXES
def test_threads_exchange_values_through_it(tmp_path, source, suffix, target):
    buffers = [("f", FLOATS), ("i", INTS)]
    if target == "opengl":
        path = tmp_path / f"kernel{suffix}"
        path.write_text(source)
        code = crosstl.translate(
            str(path), backend=target, format_output=False, source_options=BLOCK
        )
        # The host defines the number of elements.
        macro = re.search(r"#ifndef (CROSSGL_THREADGROUP_\w+)", code).group(1)
        version, rest = code.split("\n", 1)
        code = f"{version}\n#define {macro} 64\n{rest}"
        values = run_code(tmp_path, "glsl", code, buffers, 2)
    else:
        options = {"suffix": suffix, "source_options": BLOCK}
        values = kernel_values(tmp_path, source, target, buffers, 2, **options)
    assert tuple(values) == EXPECTED[source]


@pytest.mark.parametrize("target", ["metal", "opencl", "mojo", "cuda", "hip"])
@PROGRAMS
@SUFFIXES
def test_a_kernel_takes_it_as_an_argument(tmp_path, source, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    form = {
        "metal": "[[threadgroup(0)]]",
        "opencl": "__local ",
        "mojo": "address_space=AddressSpace.SHARED]",
    }
    assert form.get(target, "extern __shared__ ") in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


def test_the_host_sizes_it(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(NEIGHBOURS)
    glsl = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "shared float k_s[CROSSGL_THREADGROUP_K_S_EXTENT];" in glsl
    wgsl = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "override k_s_bytes: i32 = 16384;" in wgsl
