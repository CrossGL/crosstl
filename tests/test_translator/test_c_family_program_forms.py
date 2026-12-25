"""Forms that whole CUDA and OpenCL C programs use, checked with values or with each target's compiler."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators


def _translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _compile(target, code):
    if not validators.missing(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


SIZED = """
template <int N> __device__ int total(const int* x) {
  int sum = 0;
  for (int i = 0; i < N; ++i) sum += x[i];
  return sum;
}
#define PART 2
__global__ void k(const int* in, int* out) {
  out[0] = total<PART * 2>(in);
  out[1] = total<PART + 1>(in + 1);
}
"""


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_a_template_argument_may_be_an_expression(tmp_path, target):
    buffers = [("i", [1, 20, 300, 4000]), ("i", [0, 0])]
    values = kernel_values(tmp_path, SIZED, target, buffers, 1, ".cu")
    assert values[1] == [4321, 4320]


WIDE_RECORDS = """
struct Entry { unsigned long long key; int count; };
__device__ Entry entry(unsigned long long key, int count) { return {key, count}; }
__global__ void k(const int* in, int* out) {
  Entry a = {1ull << 40, in[0]};
  Entry b = entry(a.key >> 38, a.count + 1);
  out[0] = (int)b.key;
  out[1] = b.count;
  b = {b.key + 5, 2};
  out[2] = (int)b.key * b.count;
}
"""


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_brace_lists_take_the_types_of_the_members(tmp_path, target):
    values = kernel_values(
        tmp_path, WIDE_RECORDS, target, [("i", [6]), ("i", [0, 0, 0])], 1, ".cu"
    )
    assert values[1] == [4, 7, 18]


@pytest.mark.parametrize("target", ("cuda", "hip", "opencl"))
def test_a_float_minimum_keeps_the_type_of_its_operands(tmp_path, target):
    source = """
__global__ void k(const double* in, double* out) {
  double w = in[0];
  out[0] = fmin(fmax(w, 0.0), 1.0) + expm1(hypot(w, w));
}
"""
    code = _translate(tmp_path, source, target)
    assert "(float)" not in code and "fminf" not in code
    _compile(target, code)


UNION = """
typedef struct { union { float f; uint u; } bits; float weight; } Cell;
__kernel void k(__global const float* in, __global uint* out) {
  Cell cell;
  cell.bits.f = in[0];
  cell.weight = in[1];
  out[0] = cell.bits.u;
  out[1] = (uint)cell.weight;
}
"""


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl", "wgsl"))
def test_a_structure_with_a_union_is_read(tmp_path, target):
    buffers = [("f", [1.0, 3.0]), ("I", [0, 0])]
    values = kernel_values(tmp_path, UNION, target, buffers, 1, ".cl")
    assert values[1] == [0x3F800000, 3]
