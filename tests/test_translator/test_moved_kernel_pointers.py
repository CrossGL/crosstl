"""Kernels of CUDA, HIP and OpenCL C that move their own pointer arguments, and functions that move their caller's."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

WALK = """
__global__ void k(int* out, const int* in) {
  int total = 0;
  while (*in) total += *in++;
  *out++ = total;
  out += 1;
  out[0] = in[-1];
  *--out = 7;
}
"""
OPENCL = WALK.replace("__global__", "__kernel").replace("int* ", "__global int* ")
REFERENCES = """
struct Reader { const int* at; int left; };
__device__ int next(const int*& p) { return *p++; }
__device__ void skip(const int*& p, int n) { for (int i = 0; i < n; i++) next(p); }
__device__ int read(Reader& r) { r.left--; return next(r.at); }
__device__ void put(int*& p, int v) { p[0] = v; }
__global__ void k(int* out, const int* in) {
  const int* q = in;
  int a = next(q);
  skip(q, 2);
  out[0] = a * 10 + *q;
  Reader r = {in + 1, 4};
  int b = read(r);
  out[1] = b * 10 + read(r) + r.left;
  int* o = out + 2;
  put(o, 6);
}
"""
ARGUMENTS = """
__device__ void put(int*& p, int v) { *p++ = v; for (int i = 0; i < 2; i++) p[i] = i; }
__global__ void k(int* out) { put(out, 4); put(out, 5); out[1] = 9; }
"""
VALUED = ["vulkan", "directx", "opengl", "wgsl", "slang"]
OTHERS = ["metal", "rust", "mojo", "opencl", "cuda", "hip"]


@pytest.mark.parametrize("target", VALUED)
@pytest.mark.parametrize(
    "source, suffix", [(WALK, ".cu"), (WALK, ".hip"), (OPENCL, ".cl")]
)
def test_a_kernel_moves_its_arguments(tmp_path, source, suffix, target):
    buffers = [("I", [0, 0, 0]), ("I", [2, 3, 4, 0])]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert values[0] == [9, 7, 4]


@pytest.mark.parametrize("target", VALUED)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_function_moves_the_pointer_of_its_caller(tmp_path, suffix, target):
    buffers = [("I", [0, 0, 0]), ("I", [2, 3, 4, 5])]
    values = kernel_values(tmp_path, REFERENCES, target, buffers, 1, suffix=suffix)
    assert values[0] == [25, 36, 6]


@pytest.mark.parametrize("target", VALUED)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_function_moves_the_argument_of_its_kernel(tmp_path, suffix, target):
    (values,) = kernel_values(
        tmp_path, ARGUMENTS, target, [("I", [0] * 4)], 1, suffix=suffix
    )
    assert values == [4, 5, 0, 9]


@pytest.mark.parametrize("target", OTHERS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "source", [WALK, REFERENCES, ARGUMENTS], ids=["walk", "references", "arguments"]
)
def test_moved_pointers_translate(tmp_path, source, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"\bk\b|kernel_k", code)
    if target in ("cuda", "hip") and source is REFERENCES:
        assert "next(int*& p)" in code.replace("const ", "")
    if target in ("cuda", "hip", "mojo", "opencl") and validators.available(target):
        result = validators.validate(target, code)
        assert result.accepted, result.log
