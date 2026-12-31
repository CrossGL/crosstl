"""Generic functions that size arrays by their value parameters, and calls whose types the arguments give."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = ["hlsl", "glsl", "cuda", "hip", "opencl", "rust", "mojo", "wgsl", "spirv"]

EXTENTS = """
const int WIDTH = 3;
shader main {
    buffer float* results;
    T last<T, n>(T x) {
        T s[((n - 1 > 0) ? n - 1 : 1)];
        s[0] = x;
        for (int i = 1; i < n - 1; i++) { s[i] = s[i - 1] + x; }
        return s[(n > 2) ? n - 2 : 0];
    }
    T both<T, m>(T x) { return last<T, m>(x) + last<T, m + 1>(x); }
    compute {
        layout(local_size_x = 1) in;
        void main() {
            results[0] = both<float, 1>(1.0) + both<float, 4>(2.0);
            results[1] = float(both<int, WIDTH>(2));
        }
    }
}
"""

# Every instance has arrays of its own sizes; an index past the end gives another value in WGSL.
SIZES = """
shader main {
    RWStructuredBuffer<uint> o @binding(0);
    uint fill<n>(uint x) {
        uint s[n]; for (uint i = 0u; i < uint(n); i++) { s[i] = x + i; }
        return s[n - 1];
    }
    uint twice<n>(uint x) {
        uint s[n * 2 + 1]; for (uint i = 0u; i < uint(n * 2 + 1); i++) { s[i] = x + i; }
        return s[n * 2];
    }
    T ends<T, n>(T x) { T s[(n > 2) ? n : 2]; s[1] = x; s[n - 1] = x; return s[1]; }
    uint all<n>(uint x) {
        return fill<n>(x) + fill<n + 2>(x) + twice<n>(x) + twice<n + 1>(x) + ends<uint, n>(x) + ends<uint, n + 1>(x);
    }
    compute { @numthreads(1, 1, 1) void main() { o[0] = all<3>(1u); o[1] = all<5>(1u); } }
}
"""

DEDUCED = """
shader main {
    buffer float* results;
    T twice<T>(T x) { return x + x; }
    T times<T, n>(T x) { T s[n]; for (int i = 0; i < n; i++) { s[i] = x; } return s[n - 1]; }
    compute {
        layout(local_size_x = 1) in;
        void main() {
            results[0] = twice(results[1]) + twice(sin(results[2]));
            results[1] = times<float, 3>(results[0]);
        }
    }
}
"""

HOST_CODE = """
#include <cuda_runtime.h>
__global__ void copy(float* out, const float* in, int n) { int i = threadIdx.x; if (i < n) out[i] = in[i]; }
int launch(float* out, const float* in, int n, cudaStream_t stream) {
  copy<<<dim3(1, 2), 256, 0, stream>>>(out, in, n);
  return static_cast<int>(cudaGetLastError());
}
extern "C" int start(float* out, const float* in, void* handle) {
  return launch(out, in, 3, static_cast<cudaStream_t>(handle));
}
"""

NULL_CHECK = """
#include <cuda_runtime.h>
__global__ void copy(float* out, const float* in) { int i = threadIdx.x; out[i] = in == nullptr ? 1.0f : in[i]; }
"""

# The helper may compare its own ``in``; the kernel's buffer of the same name has no null state.
NAMED_ALIKE = """
#include <cuda_runtime.h>
__device__ float first(const float* in) { return in == nullptr ? 0.0f : in[0]; }
__global__ void copy(float* out, const float* in) {
  int i = threadIdx.x; float own[2] = {1.0f, 2.0f};
  out[i] = first(i > 0 ? own : nullptr) + (in == nullptr ? 1.0f : in[i]);
}
"""

DECLARED = """
#include <metal_stdlib>
using namespace metal;
template<typename T> T twice(T x);
template<> inline float twice<float>(float x) { return 2.0f * x; }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = 3.0f; thread float* p = nullptr;
  if (i > 1) p = &v;
  out[i] = twice<float>(p == nullptr ? 1.0f : *p);
}
"""


def _check(tmp_path, source, target, suffix):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source", [EXTENTS, DEDUCED])
def test_every_target_takes_the_program(tmp_path, source, target):
    _check(tmp_path, source, target, "cgl")


# Rust output refuses the explicit specialization.
@pytest.mark.parametrize("target", [name for name in TARGETS if name != "rust"])
def test_a_local_pointer_is_compared_beside_a_declared_template(tmp_path, target):
    _check(tmp_path, DECLARED, target, "metal")


def test_the_sizes_are_numbers(tmp_path):
    code = _check(tmp_path, EXTENTS, "opencl", "cgl")
    assert "s[3];" in code and "s[1];" in code
    assert "last_float_5" in code and "last_int_4" in code


@pytest.mark.parametrize("target", TARGETS)
def test_host_code_stays_out_of_the_shader(tmp_path, target):
    code = _check(tmp_path, HOST_CODE, target, "cu")
    assert "launch(" not in code and "start(" not in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_buffer_can_be_null_where_it_is_a_pointer(tmp_path, target):
    assert "== nullptr" in _check(tmp_path, NULL_CHECK, target, "cu")


@pytest.mark.parametrize("target", ["hlsl", "glsl", "wgsl", "spirv", "rust"])
@pytest.mark.parametrize("source", [NULL_CHECK, NAMED_ALIKE])
def test_the_host_says_whether_a_bound_buffer_is_null(tmp_path, source, target):
    path = tmp_path / "program.cu"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    names = set(re.findall(r"\w+is_null\b", code))
    assert any(re.fullmatch("copy_in_*is_null", name) for name in names), names


@pytest.mark.parametrize("source", [NULL_CHECK, NAMED_ALIKE])
def test_a_bound_buffer_has_no_null_state_in_mojo(tmp_path, source):
    with pytest.raises(Exception, match="null"):
        _check(tmp_path, source, "mojo", "cu")


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_instances_have_arrays_of_their_own_sizes(tmp_path, target):
    values = kernel_values(tmp_path, SIZES, target, [("I", [0, 0])], 1, ".cgl")
    assert values == [[26, 38]]


def test_sizes_of_rust_arrays(tmp_path):
    code = _check(tmp_path, SIZES, "rust", "cgl")
    sizes = {int(size) for size in re.findall(r"let mut s: \[u32; (\d+)\]", code)}
    assert sizes == {3, 4, 5, 6, 7, 9, 11, 13}
