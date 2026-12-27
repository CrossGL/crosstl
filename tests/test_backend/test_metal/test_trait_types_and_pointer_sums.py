"""Names for library types and sums of pointers, as PyTorch's and llama.cpp's matrix products write them.

A trait can pick a SIMD-group matrix type, a named constant can give its extents, and ``p + n`` is an address also
where ``p`` points to a structure with a conversion operator or is what a function returns.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"


def _metal(tmp_path, source):
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + source, encoding="utf-8")
    return crosstl.translate(str(path), "metal", format_output=False)


MATRIX_PRODUCT = """
constant constexpr int kDim = 8;
template <typename T> struct Block {};
template <> struct Block<float> { using matrix = simdgroup_float8x8; };
template <> struct Block<half> { using matrix = simdgroup_half8x8; };
template <typename T, int B>
kernel void product(device const T* a [[buffer(0)]], device float* o [[buffer(1)]]) {
  using M = typename Block<T>::matrix;
  M left[2];
  constexpr int tiles = B / kDim;
  simdgroup_matrix<float, kDim, kDim> sum[tiles][tiles];
  sum[0][1] = simdgroup_matrix<float, kDim, kDim>(0.0f);
  simdgroup_load(left[1], a, 8);
  simdgroup_multiply_accumulate(sum[0][1], left[1], left[1], sum[0][1]);
  simdgroup_store(sum[0][1], o, 8);
}
template [[host_name("product_half")]] kernel void product<half, 16>(device const half*, device float*);
"""


def test_a_trait_and_a_constant_name_a_simdgroup_matrix(tmp_path):
    code = _metal(tmp_path, MATRIX_PRODUCT)
    assert "simdgroup_matrix<half, 8, 8> left[2];" in code
    assert "simdgroup_matrix<float, 8, 8> sum[2][2];" in code
    assert "simdgroup_multiply_accumulate(sum[0][1], left[1], left[1], sum[0][1]);" in (
        code
    )


VECTOR_NAMES = """
namespace lib { namespace metal {
namespace detail {
template <typename T> struct vectors {};
template <> struct vectors<bfloat> { using four = bfloat4; };
}
template <typename T> using four_t = typename detail::vectors<T>::four;
} }
using Pair = ulong2;
template <typename T>
kernel void run(device T* values [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  using V = typename lib::metal::four_t<T>;
  using W = ulong4;
  device V* rows = reinterpret_cast<device V*>(values + 4);
  W wide = W(i);
  Pair pair = Pair(wide.xy);
  rows[i] = V(o[i]);
  o[i] = float(rows[i].y) + float(pair.x);
}
template [[host_name("run_b")]] kernel void run<bfloat>(device bfloat*, device float*, uint);
"""


def test_local_names_of_brain_float_and_64_bit_vectors(tmp_path):
    code = _metal(tmp_path, VECTOR_NAMES)
    assert re.search(
        r"device bfloat4 ?\* ?rows = reinterpret_cast<device bfloat4 ?\*>", code
    )
    assert "ulong4 wide = ulong4(i);" in code
    assert "ulong2 pair = ulong2(wide.xy);" in code
    assert not re.search(r"\b[VW]\b", code)


CONVERTIBLE = """
struct Small { uint bits; operator float() const { return float(bits) * 0.5f; } };
kernel void run(device const Small* b [[buffer(0)]], device float* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  const auto column = b + 2 * i;
  device const uint* raw = reinterpret_cast<device const uint*>(column + 1);
  o[i] = float(raw[0]) + (column[0] + 2.0f) + float(b[i]);
}
"""


def test_a_pointer_to_a_convertible_structure_is_no_number(tmp_path):
    code = _metal(tmp_path, CONVERTIBLE)
    assert re.search(r"device Small ?\* ?column = b \+ 2 \* i;", code)
    assert "(column + 1)" in code


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_values_behind_a_pointer_to_a_convertible_structure(tmp_path, target):
    buffers = [("i", [10, 20, 30, 40, 50, 60]), ("f", [0.0] * 2)]
    values = kernel_values(tmp_path, PRELUDE + CONVERTIBLE, target, buffers, 2)
    assert values[1] == [20 + 5 + 2 + 5, 40 + 15 + 2 + 10]


RETURNED = """
struct Shape { uint stride; };
inline device const char* row(constant Shape& shape, device const char* data, short t) {
  return data + uint(t) * shape.stride;
}
kernel void run(constant Shape& shape [[buffer(0)]], device const char* data [[buffer(1)]],
                device uint* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const uint* rows[2];
  for (short t = 0; t < 2; ++t) { rows[t] = (device const uint*) row(shape, data, t) + 1; }
  o[i] = rows[i & 1][0];
}
"""


def test_a_cast_keeps_the_address_space_of_a_returned_pointer(tmp_path):
    code = _metal(tmp_path, RETURNED)
    assert re.search(
        r"rows\[t\] = \(?reinterpret_cast<(?:const device|device const) uint ?\*>\(row\(",
        code,
    )
