"""The constants of ``numeric_limits`` in functions that are written out for the types of their calls.

PyTorch's ``frexp`` splits a number at ``numeric_limits<T>::digits - 1``. The value is known once ``T`` is, so it has to
be read in every instance, whichever step writes the instance.
"""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessing.support import MetalStaticAssertionError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = """
kernel void k(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  BODY
}
"""

MANTISSA = """
template <typename T, typename U>
static T mantissa(const T x, thread int& exponent) {
  constexpr int MANT = numeric_limits<T>::digits - 1;
  constexpr int EXP = int(sizeof(T)) * 8 - MANT - 1;
  constexpr U mask = (U(1) << MANT) - 1;
  constexpr int bias = (1 << (EXP - 1)) - 1;
  const U bits = as_type<U>(x);
  exponent = int((bits >> MANT) & ((U(1) << EXP) - 1)) - bias + 1;
  return as_type<T>(U((bits & (U(1) << (MANT + EXP))) | (U(bias - 1) << MANT) | (bits & mask)));
}
""" + KERNEL.replace(
    "BODY",
    """int e = 0;
  out[2 * i] = mantissa<float, uint>(in[i], e);
  out[2 * i + 1] = float(e);""",
)

ARGUMENTS = """
constexpr constant int kBits = numeric_limits<ushort>::digits;
template <int N> static float last(float x) {
  float t[N];
  for (int j = 0; j < N; j++) { t[j] = x + j; }
  return t[N - 1];
}
template <typename T, int D = numeric_limits<T>::digits> struct Holder { static constexpr constant int d = D; };
template <typename T> static float held(float x) {
  static_assert(metal::numeric_limits<T>::digits > 8, "a wide type");
  return float(Holder<T>::d) + last<metal::numeric_limits<T>::digits10>(x);
}
""" + KERNEL.replace(
    "BODY", "out[2 * i] = held<half>(in[i]); out[2 * i + 1] = held<int>(in[i]) + kBits;"
)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_function_reads_the_format_of_its_type(tmp_path, target):
    buffers = [("f", [1.0, -6.0, 0.15625]), ("f", [0.0] * 6)]
    values = kernel_values(tmp_path, HEADER + MANTISSA, target, buffers, 3)
    assert values[1] == [0.5, 1.0, -0.75, 3.0, 0.625, -2.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_limits_as_template_arguments_and_in_assertions(tmp_path, target):
    buffers = [("f", [1.0, 2.5]), ("f", [0.0] * 4)]
    values = kernel_values(tmp_path, HEADER + ARGUMENTS, target, buffers, 2)
    # half has 11 binary and 3 decimal digits, int 31 and 9, and ushort 16 binary ones.
    assert values[1] == [14.0, 56.0, 15.5, 57.5]


def test_an_assertion_that_a_format_fails_is_reported(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + ARGUMENTS.replace("held<half>", "held<char>"))
    with pytest.raises(MetalStaticAssertionError) as error:
        crosstl.translate(str(path), backend="directx", format_output=False)
    assert "a wide type" in str(error.value)
