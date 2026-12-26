"""CUDA loops over a brace list go over an array, and over pointers once for each of them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
struct B { float3 lo; __device__ void grow(const float3& p) { lo.x = fminf(lo.x, p.x); } };
struct T { float3 a, b; };
__global__ void k(const T* t, float* o) {
  const T& q = t[0]; B b{make_float3(9,9,9)}; for (const float3* p : {&q.a, &q.b}) b.grow(*p);
  float s = 0; for (float x : {o[0], 2.0f, 3.0f}) { if (x == 2.0f) continue; s += x; }
  for (auto i : {1, 2}) for (int j : {3, 4}) s += i * j;
  o[0] = s + b.lo.x;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    buffers = [("f", [4.0, 0, 0, 2.5, 0, 0]), ("f", [1.0])]
    values = kernel_values(
        tmp_path, SOURCE, target, buffers, 1, suffix=".cu", dx_layout=True
    )
    assert values[1] == [1.0 + 3.0 + 21.0 + 2.5]


@pytest.mark.parametrize("target", ("cuda", "hip", "metal", "opencl"))
def test_the_body_is_written_for_each_pointer(tmp_path, target):
    path = tmp_path / "loops.cu"
    path.write_text(SOURCE, encoding="utf-8")
    written = crosstl.translate(str(path), backend=target, format_output=False)
    assert written.count("B_grow(") + written.count(".grow(") >= 2
