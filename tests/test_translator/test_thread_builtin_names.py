"""Variables named like CUDA's thread built-ins, and the kernel parameters that become those built-ins."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

OPENCL = """
uint cell(uint blockIdx, uint threadIdx, uint blockDim) { return blockIdx * blockDim + threadIdx; }
__kernel void k(__global uint* o, __global uint* gridDim) {
  uint warpSize[2] = {4, 5};
  uint i = get_global_id(0);
  o[i] = cell(gridDim[i], i, warpSize[1]);
}
"""
CUDA = """
__device__ unsigned int hash(uint3 blockIdx, uint3 gridDim) { return blockIdx.y * gridDim.x + blockIdx.x; }
__device__ unsigned int group() { return blockIdx.x * 100 + blockDim.x; }
__global__ void k(unsigned int* o) {
  unsigned int i = blockIdx.x;
  {
    unsigned int blockDim = 7;
    o[i] = hash(make_uint3(1, 2, 3), make_uint3(blockDim, 4, 4));
  }
  o[i + 2] = group() + blockDim.x;
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
uint cell(uint blockIdx, uint3 threadIdx) { return blockIdx * 8 + threadIdx.y; }
kernel void k(device uint* o [[buffer(0)]], uint3 blockDim [[threads_per_threadgroup]],
              uint3 gridDim [[threadgroups_per_grid]], uint i [[thread_position_in_grid]]) {
  uint warpSize = 4;
  o[i] = cell(i, blockDim) + warpSize + gridDim.x;
}
"""
VALUED = ["vulkan", "directx", "opengl", "wgsl", "slang"]


def translate(tmp_path, source, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", VALUED)
def test_opencl_variables_are_not_builtins(tmp_path, target):
    buffers = [("I", [0, 0]), ("I", [3, 6])]
    values = kernel_values(tmp_path, OPENCL, target, buffers, 2, suffix=".cl")
    assert values[0] == [15, 31]


@pytest.mark.parametrize("target", VALUED)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_variable_hides_a_builtin_only_in_its_scope(tmp_path, suffix, target):
    buffers = [("I", [0] * 4)]
    (values,) = kernel_values(tmp_path, CUDA, target, buffers, 2, suffix=suffix)
    assert values == [15, 15, 2, 102]


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "source, suffix", [(OPENCL, ".cl"), (CUDA, ".cu"), (METAL, ".metal")]
)
def test_output_never_hides_the_builtins(tmp_path, source, suffix, target):
    code = translate(tmp_path, source, suffix, target)
    names = "threadIdx|blockIdx|blockDim|gridDim|warpSize"
    declared = rf"\b(?:u?int[23]?|unsigned int)\s*\*?\s*(?:{names})\b(?!\.)"
    assert not re.search(declared, code), code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_group_sizes_are_not_kernel_arguments(tmp_path, target):
    code = translate(tmp_path, METAL, ".metal", target)
    (parameters,) = re.findall(r"__global__ void k\((.*?)\)", code)
    assert "," not in parameters
    assert "make_uint3(blockDim.x, blockDim.y, blockDim.z)" in code
    assert "gridDim.x" in code


SELECT = """
__kernel void k(__global float* o, __global float* v) {
  uint i = get_global_id(0);
  o[i] = select(1.0f, 2.0f, isgreater(v[i], 1.5f)) + select(v[i], 30.0f, i > 0);
}
"""


@pytest.mark.parametrize("target", VALUED)
def test_select_of_single_values(tmp_path, target):
    buffers = [("f", [0.0, 0.0]), ("f", [2.0, 1.0])]
    values = kernel_values(tmp_path, SELECT, target, buffers, 2, suffix=".cl")
    assert values[0] == [4.0, 31.0]


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "rust", "mojo", "opencl"])
def test_select_of_single_values_translates(tmp_path, target):
    code = translate(tmp_path, SELECT, ".cl", target)
    assert target == "opencl" or "select" not in code
