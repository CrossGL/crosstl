"""Enumerations in the values that the host gives a kernel."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

OPENCL = """
typedef enum { LINEAR, NEAREST = 4 } Mode;
typedef struct { Mode m; int n; } S;
int pick(Mode m) { switch (m) { case LINEAR: return 1; case NEAREST: return 2; default: return 3; } }
kernel void k(global int *o, global const S *s, Mode mode, int extra) {
  Mode a = mode;
  int c = mode;
  o[0] = pick(a) + 10 * pick(s[0].m) + 100 * (mode == NEAREST) + 1000 * c + extra;
}
"""
CUDA = """
enum Mode : int { LINEAR, NEAREST = 4 };
struct S { Mode m; int n; };
__device__ int pick(Mode m) { switch (m) { case LINEAR: return 1; case NEAREST: return 2; default: return 3; } }
__global__ void k(int *o, const S *s, Mode mode) {
  Mode a = mode;
  int c = mode;
  o[0] = pick(a) + 10 * pick(s[0].m) + 100 * (mode == NEAREST) + 1000 * c + s[0].n;
}
"""
TWO_KERNELS = """
enum class Kind : unsigned char { Leaf, Branch = 3 };
__global__ void first(int* o) { Kind k = Kind::Branch; o[0] = (int)k; }
__global__ void second(int* o) { Kind k = Kind::Leaf; o[1] = (int)k; }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    ("source", "suffix", "argument"),
    ((OPENCL, ".cl", [4, 5, 0, 0]), (CUDA, ".cu", [4, 0, 0, 0])),
    ids=("opencl", "cuda"),
)
def test_a_kernel_takes_an_enumeration(tmp_path, target, source, suffix, argument):
    buffers = [("i", [0]), ("i", [0, 7]), ("i", argument)]
    (value,), *_ = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert value == 4112 + (argument[1] or 7)


@pytest.mark.parametrize(
    "target",
    ("directx", "metal", "mojo", "rust", "slang", "vulkan", "wgsl", "cuda", "opencl"),
)
def test_a_one_byte_enumeration_keeps_every_kernel(tmp_path, target):
    path = tmp_path / "kernels.cu"
    path.write_text(TWO_KERNELS)
    reflected = crosstl.translate(str(path), backend=target, format_output=False)
    stages = {
        "directx": "[numthreads(",
        "metal": "kernel void",
        "mojo": "def ",
        "rust": "#[spirv(compute(",
        "slang": '[shader("compute")]',
        "vulkan": "OpEntryPoint",
        "wgsl": "@compute",
        "cuda": "__global__",
        "opencl": "__kernel",
    }
    assert reflected.count(stages[target]) >= 2
