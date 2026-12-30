"""``__shared__`` variables of CUDA's and HIP's device functions are one block's memory in every target.

Such a variable is static: every call in a block reaches the same one. Metal and OpenCL C declare group memory only in
a kernel, and WGSL and Mojo output refused the program.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SOURCE = """
template <typename T> __device__ T total(const T* src, unsigned n) {
    __shared__ T shr[4];
    unsigned t = threadIdx.x;
    shr[t] = src[4 * n + t];
    __syncthreads();
    T s = shr[0] + shr[1] * shr[3];
    __syncthreads();
    return s;
}
__device__ unsigned picked(unsigned x) {
    __shared__ unsigned shr;
    if (threadIdx.x == 2) shr = x;
    __syncthreads();
    unsigned r = shr;
    __syncthreads();
    return r;
}
__global__ void k(const unsigned* a, const float* b, unsigned* o, float* f) {
    __shared__ unsigned own[2];
    unsigned n = blockIdx.x, i = 4 * n + threadIdx.x;
    if (threadIdx.x < 2) own[threadIdx.x] = a[i];
    __syncthreads();
    o[i] = total(a, n) + 1000 * picked(a[i]) + total(a, 1 - n) + 100000 * own[1];
    f[i] = total(b, n);
}
"""
WORDS = [1, 2, 3, 4, 5, 6, 7, 8]
NUMBERS = [0.5, 2.0, 3.0, 4.0, 1.5, 6.0, 7.0, 0.25]
OPTIONS = {"source_options": {"threadgroup_size": [4, 1, 1]}}


def _expected():
    totals = [WORDS[4 * n] + WORDS[4 * n + 1] * WORDS[4 * n + 3] for n in (0, 1)]
    words = [
        totals[0] + totals[1] + 1000 * WORDS[4 * n + 2] + 100000 * WORDS[4 * n + 1]
        for n in (0, 1)
    ]
    numbers = [NUMBERS[4 * n] + NUMBERS[4 * n + 1] * NUMBERS[4 * n + 3] for n in (0, 1)]
    return [w for w in words for _ in range(4)], [x for x in numbers for _ in range(4)]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", list(VALUE_TARGETS))
def test_a_block_shares_the_memory_of_a_function(tmp_path, target, suffix):
    language = VALUE_TARGETS[target]
    if language and not validators.available(language):
        pytest.skip(f"no compiler for {target}")
    buffers = [("I", WORDS), ("f", NUMBERS), ("I", [0] * 8), ("f", [0.0] * 8)]
    values = kernel_values(tmp_path, SOURCE, target, buffers, 2, suffix, **OPTIONS)
    words, numbers = _expected()
    assert [list(values[2]), list(values[3])] == [words, numbers]


DECLARED = {
    "metal": "threadgroup uint shr_1[4];",
    "opencl": "__local uint shr_1[4];",
    "mojo": "var shr_1 = stack_allocation[4, UInt32,",
}


@pytest.mark.parametrize("target", sorted(DECLARED))
def test_the_kernel_declares_the_memory(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), target, format_output=False, **OPTIONS)
    line = next(line for line in code.splitlines() if DECLARED[target] in line)
    before = code[: code.index(line)]
    # Nothing between the kernel's own name and the declaration starts another function.
    assert re.search(r"\bk(ernel_k)?\([^\n]*\n(?:    [^\n]*\n)*\Z", before)
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log


def test_a_metal_function_keeps_no_memory(tmp_path):
    """Metal allows the declaration only in a kernel, so its sources get no such memory for a function."""
    path = tmp_path / "kernel.metal"
    path.write_text("""
uint of(uint x) { threadgroup uint shared_value; shared_value = x; return shared_value; }
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = of(i); }
""")
    with pytest.raises(ValueError, match="workgroup"):
        crosstl.translate(str(path), "wgsl", format_output=False)
