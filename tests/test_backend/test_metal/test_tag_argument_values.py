"""Overloads that an empty structure selects, and parameters without a name: ``pick(Tag1{}, x)`` and ``T low(T)``."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = (
    "kernel void main0(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],"
    " uint i [[thread_position_in_grid]])"
)
# Each program and what it leaves in ``out``, where ``in[k]`` is ``k + 5``.
CASES = {
    "overloads": (
        """
struct Tag0 {};
struct Tag1 {};
struct P {
  float a;
  float b;
};
float pick(Tag0, float x) { return x; }
float pick(Tag1, float x) { return x * 2.0f; }
float pick(P p, float x) { return p.a + p.b + x; }
float pick(Tag0, Tag1) { return 7.0f; }
KERNEL {
  out[0] = pick(Tag0{}, in[0]);
  out[1] = pick(Tag1{}, in[0]);
  out[2] = pick(P{}, in[0]);
  out[3] = pick(P{1.0f, 2.0f}, in[0]);
  out[4] = pick(Tag0{}, Tag1{});
  out[5] = pick(P{1.0f}, in[0]);
}
""",
        [5, 10, 5, 8, 7, 6],
    ),
    "template arguments": (
        """
template <int N> struct Tag {};
template <typename T> struct Box {
  T v;
};
template <typename T> float size_of(T) { return float(sizeof(T)); }
float pick(Tag<0>, float x) { return x; }
float pick(Tag<1>, float x) { return x * 2.0f; }
template <typename T> T twice(T a, int) {
  Box<T> b;
  b.v = a;
  return b.v + a;
}
KERNEL {
  out[0] = size_of(1.0f);
  out[1] = pick(Tag<0>(), in[0]);
  out[2] = pick(Tag<1>{}, in[0]);
  out[3] = twice(in[0], 1);
}
""",
        [4, 5, 10, 10],
    ),
    "a parameter of a dependent type": (
        """
template <typename T> struct Limits;
template <> struct Limits<float> {
  static constexpr constant float lo = -1.5f;
  static constexpr constant int bits = 32;
};
template <> struct Limits<int> {
  static constexpr constant int lo = -7;
  static constexpr constant int bits = 31;
};
template <typename T> T low(T) { return Limits<T>::lo; }
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = low(1.0f) + low(3);
  out[1] = Limits<float>::bits + Limits<int>::bits;
}
""",
        [-8.5, 63],
    ),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_values(tmp_path, target, case):
    source, expected = CASES[case]
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + source.replace(
        "KERNEL", KERNEL
    )
    buffers = [("f", [k + 5 for k in range(16)]), ("f", [0] * len(expected))]
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert values[1] == pytest.approx(expected)
