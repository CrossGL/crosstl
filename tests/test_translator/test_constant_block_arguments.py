"""Constant blocks whose arrays are passed to functions, and blocks beside a buffer of the same name."""

import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

UNPACK = """
#include <metal_stdlib>
#include <metal_array>
using namespace metal;

template <uint N>
struct Shape {
  array<long, N> strides;
  array<long, N> sizes;
  array<float, N - 2> scales;
  bool centered;
};

template <typename T, uint N>
inline vec<T, N> to_vec(constant array<T, N>& a) {
  vec<T, N> v;
  for (uint i = 0; i < N; i++) {
    v[i] = a[i];
  }
  return v;
}

kernel void locate(
    device float* result [[buffer(0)]],
    constant Shape<3>& shape [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  const auto strides = to_vec(shape.strides);
  const auto sizes = to_vec(shape.sizes);
  result[i] = float(strides[i] * sizes.z) + (shape.centered ? shape.scales[0] : 0.0f);
}
"""
RESULT_AS_ARGUMENT = """
shader Weights {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        layout(binding = 0) buffer float* results;
        float[3] weights(float x) {
            float found[3];
            found[0] = x;
            found[1] = x + 1.0;
            found[2] = 2.0 * x;
            return found;
        }
        float total(constant float a[3]) {
            float sum = 0.0;
            for (int i = 0; i < 3; i++) { sum += a[i]; }
            return sum;
        }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            results[i] = total(weights(float(i) + 1.5));
        }
    }
}
"""
HEADER = """
#include <metal_stdlib>
using namespace metal;
template <int N> struct Params { int count; int size[N]; long strides[N + 2]; };
"""
POINTER = """
kernel void one(device float* o [[buffer(0)]], constant Params<1>* params [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  o[i] = float(params->count + params->size[0] + params->strides[2]);
}
"""
REFERENCE = """
kernel void two(device float* o [[buffer(0)]], constant Params<2>& params [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  o[i] = float(params.count + params.size[1] + params.strides[3]);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_a_function_reads_an_array_of_a_block(tmp_path, target):
    shape = struct.unpack(
        "<14I", struct.pack("<6qf?3x", 3, 5, 7, 11, 13, 17, 0.25, True)
    )
    buffers = [("f", [0.0] * 3), ("I", shape)]
    values = kernel_values(tmp_path, UNPACK, target, buffers, 3)
    assert list(values[0]) == [51.25, 85.25, 119.25]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_returned_array_is_an_argument(tmp_path, target):
    values = kernel_values(
        tmp_path, RESULT_AS_ARGUMENT, target, [("f", [0.0, 0.0])], 2, suffix=".cgl"
    )
    assert list(values[0]) == [7.0, 11.0]


@pytest.mark.parametrize("kernels", [(POINTER, REFERENCE), (REFERENCE, POINTER)])
def test_a_block_beside_another_kernels_buffer_of_its_name(tmp_path, kernels):
    path = tmp_path / "kernels.metal"
    path.write_text(HEADER + "".join(kernels), encoding="utf-8")
    code = crosstl.translate(str(path), "vulkan", format_output=False)
    assert code.count("OpEntryPoint GLCompute") == 2
    if not shutil.which("spirv-as") or not shutil.which("spirv-val"):
        pytest.skip("needs spirv-as and spirv-val")
    text, binary = tmp_path / "kernels.spvasm", str(tmp_path / "kernels.spv")
    text.write_text(code)
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(text), "-o", binary],
        ["spirv-val", "--target-env", "vulkan1.1", "--scalar-block-layout", binary],
    ):
        ran = subprocess.run(command, capture_output=True, text=True, timeout=60)
        assert ran.returncode == 0, ran.stderr
