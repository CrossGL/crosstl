"""Kernels and functions that take a pointer to arrays, ``int (*rows)[3]``, in CUDA, HIP and OpenCL C."""

import pytest

import crosstl
from crosstl.backend.CUDA.array_pointers import ArrayPointerUnsupportedError
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

CUDA = """
__device__ int total(const int (*r)[3], int n) {
  int s = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < 3; ++j) s += r[i][j] * (i + 1); return s; }
__device__ void put(float (*w)[2][2], int i, float v) { w[i][1][0] = v; (*(w + i))[0][1] = v * 2; }
__global__ void k(const int (*a)[3], float w[][2][2], int *o) {
  int i = blockIdx.x; int own[2][3] = {{1, 2, 3}, {4, 5, 6}};
  put(w, i, (float)(i + 1)); own[i][0] += 1;
  o[i] = total(a, 2) + total(own, 2) * 100 + total(a + 1, 1) * 10000 + (*a)[1] * 1000000; }
"""
HIP = "#include <hip/hip_runtime.h>\n" + CUDA
OPENCL = """
int total(__global const int (*r)[3], int n) {
  int s = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < 3; ++j) s += r[i][j] * (i + 1); return s; }
void put(__global float (*w)[2][2], int i, float v) { w[i][1][0] = v; (*(w + i))[0][1] = v * 2; }
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void k(__global const int (*a)[3], __global float (*w)[2][2], __global int *o) {
  int i = get_group_id(0); put(w, i, (float)(i + 1));
  o[i] = total(a, 2) + (37 + i) * 100 + total(a + 1, 1) * 10000 + (*a)[1] * 1000000; }
"""
SOURCES = {".cu": CUDA, ".hip": HIP, ".cl": OPENCL}


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_the_rows_that_a_pointer_reaches(tmp_path, suffix, target):
    buffers = [("i", list(range(1, 10))), ("f", [0.0] * 8), ("i", [0, 0])]
    values = kernel_values(tmp_path, SOURCES[suffix], target, buffers, 2, suffix=suffix)
    assert values[1] == [0.0, 2.0, 1.0, 0.0, 0.0, 4.0, 2.0, 0.0]
    assert values[2] == [2153736, 2153836]


def translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo", "metal", "slang"])
def test_the_translation_compiles(tmp_path, suffix, target):
    code = translate(tmp_path, SOURCES[suffix], target, suffix)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


BYTES = """__global__ void k(const unsigned char (*z)[4], short (*w)[2][2], int *o) {
  int i = blockIdx.x; o[i] = z[i][2]; w[i][1][0] = (short)i; }"""


@pytest.mark.parametrize("target", ["hlsl", "glsl", "spirv", "wgsl", "slang"])
def test_rows_of_bytes(tmp_path, target):
    code = translate(tmp_path, BYTES, target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "body, reason",
    [
        ("auto r = x; o[0] = r[0][1];", "moves the pointer or keeps it"),
        ("x += 1; o[0] = x[0][1];", "moves the pointer or keeps it"),
    ],
)
def test_a_pointer_that_a_kernel_moves_is_refused(tmp_path, body, reason):
    source = f"__global__ void k(int (*x)[3], int *o) {{ {body} }}"
    with pytest.raises(ArrayPointerUnsupportedError, match=reason):
        translate(tmp_path, source, "directx")
