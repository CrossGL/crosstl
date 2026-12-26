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
    language = {"directx": "hlsl", "vulkan": "spirv"}.get(target, target)
    if not validators.missing(language):
        result = validators.validate(language, code, "compute")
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
  int copy[2 * PART];
  for (int i = 0; i < 2 * PART; ++i) copy[i] = in[i] + 1;
  out[1] = total<PART + 1>(copy + 1) + total<2 * PART>(copy);
}
"""


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_a_template_argument_may_be_an_expression(tmp_path, target):
    buffers = [("i", [1, 20, 300, 4000]), ("i", [0, 0])]
    values = kernel_values(tmp_path, SIZED, target, buffers, 1, ".cu")
    assert values[1] == [4321, 4323 + 4325]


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


LOOP_NAMES = """
struct Turn { int loop; };
__global__ void k(const int* in, int* out) {
  int loop = in[0];
  loop++;
  loop = loop + 1;
  loop *= 2;
  out[0] = loop;
  { int loop[2]; loop[0] = in[1]; loop[1] = 1; out[1] = loop[0] + loop[1]; }
  { Turn loop; loop.loop = in[2]; out[2] = loop.loop; }
}
"""


@pytest.mark.parametrize("target", tuple(VALUE_TARGETS))
def test_a_variable_may_be_called_loop(tmp_path, target):
    buffers = [("i", [3, 5, 7]), ("i", [0, 0, 0])]
    values = kernel_values(tmp_path, LOOP_NAMES, target, buffers, 1, ".cu")
    assert values[1] == [10, 6, 7]


KERNELS_WITH_ONE_NAME = """
__global__ void whole(int* o, long long d) { o[0] = (int)(o[1] + d / 2); }
__global__ void real(float* o, float d) { o[0] = o[1] + d / 2; }
"""


@pytest.mark.parametrize("target", ("wgsl", "vulkan", "directx", "slang"))
def test_arguments_of_other_kernels_do_not_give_a_name_its_type(tmp_path, target):
    _compile(target, _translate(tmp_path, KERNELS_WITH_ONE_NAME, target))


def test_brain_floats_are_metal_kernel_arguments(tmp_path):
    source = """
struct Pair { __nv_bfloat16 a; __nv_bfloat16 b[2]; int c; };
__global__ void fill(__nv_bfloat16* o, __nv_bfloat16 v, int n) {
  for (int i = 0; i < n; i++) o[i] = v;
}
__global__ void pick(__nv_bfloat16* o, Pair p) { o[p.c] = p.b[1]; }
"""
    code = " ".join(_translate(tmp_path, source, "metal").split())
    assert "bfloat v; char _pad1[2]; int n;" in code
    assert "bfloat a; bfloat b[2]; int c;" in code
