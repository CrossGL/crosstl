"""Functions that end their own recursion with ``if constexpr``, and constants that structures compute recursively.

Only the branch that an instantiation keeps is instantiated ([stmt.if]/2), so ``sum<N - 1>`` in the other one does not
instantiate ``sum<-1>``.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = (
    "kernel void main0(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],"
    " uint i [[thread_position_in_grid]])"
)
# Each program and what it leaves in ``out``, where ``in[k]`` is ``k + 5``.
CASES = {
    "kept branches": (
        """
template <int N> struct Poly {
  static constexpr constant int degree = N;
  float at(thread const float *c, float x) const {
    if constexpr (degree == 0) return c[0];
    else {
      Poly<N - 1> lower;
      return lower.at(c + 1, x) * x + c[0];
    }
  }
};
template <typename T> struct Kind {
  static constexpr constant bool wide = false;
};
template <> struct Kind<float4> {
  static constexpr constant bool wide = true;
};
template <typename T> float total(T v) {
  if constexpr (is_same_v<T, float>) return v;
  else if constexpr (is_same_v<T, float2>) return v.x + v.y;
  else return v.x + v.y + v.z;
}
template <typename T> float first(T v) {
  if constexpr (Kind<T>::wide) {
    return v.w;
  } else {
    return v;
  }
}
template <int N> float halves(float x) {
  constexpr int half_ = N / 2;
  if constexpr (half_ > 0)
    for (int k = 0; k < 2; k++) x += halves<half_>(1.0f);
  return x;
}
template <typename T> T add(T a) { return a; }
template <typename T, typename... Rest> T add(T a, Rest... rest) {
  if constexpr (sizeof...(Rest) > 0) return a + add(rest...);
  else return a;
}
template <int N, int M> int gcd_() {
  if constexpr (M == 0) return N;
  else return gcd_<M, N % M>();
}
KERNEL {
  float v[4] = {in[0], 2.0f, 3.0f, in[1]};
  Poly<3> p;
  out[0] = p.at(v, 2.0f);
  out[1] = total(in[0]);
  out[2] = total(float2(in[0], in[1]));
  out[3] = total(float3(in[0], in[1], in[2]));
  out[4] = first(in[3]);
  out[5] = first(float4(1, 2, 3, in[4]));
  out[6] = halves<8>(in[0]);
  out[7] = add(in[0], in[1], in[2], in[3]);
  out[8] = gcd_<48, 36>();
}
""",
        [69, 5, 11, 18, 8, 9, 19, 26, 12],
    ),
    "without braces": (
        """
template <int N> float sum(thread const float *v) {
  if constexpr (N == 0) return 0.0f;
  else return v[N - 1] + sum<N - 1>(v);
}
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = sum<4>(v);
}
""",
        [10],
    ),
    "with braces": (
        """
template <int N> float sum(thread const float *v) {
  if constexpr (N == 0) {
    return 0.0f;
  } else {
    return v[N - 1] + sum<N - 1>(v);
  }
}
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = sum<4>(v);
}
""",
        [10],
    ),
    "without another branch": (
        """
template <int N> float sum(thread const float *v) {
  float r = v[N - 1];
  if constexpr (N > 1) { r += sum<N - 1>(v); }
  return r;
}
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = sum<4>(v);
}
""",
        [10],
    ),
    "one statement": (
        """
template <int N> float sum(thread const float *v) {
  float r = v[N - 1];
  if constexpr (N > 1) r += sum<N - 1>(v);
  return r;
}
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = sum<4>(v);
}
""",
        [10],
    ),
    "recursive constants": (
        """
template <int N> struct Fact {
  static constexpr constant int value = N * Fact<N - 1>::value;
};
template <> struct Fact<0> {
  static constexpr constant int value = 1;
};
template <int N> int fib() { return fib<N - 1>() + fib<N - 2>(); }
template <> int fib<0>() { return 0; }
template <> int fib<1>() { return 1; }
template <uint N> struct Log2 {
  enum { value = 1 + Log2<N / 2>::value };
};
template <> struct Log2<1> {
  enum { value = 0 };
};
template <int N> float sum(thread const float *v) {
  if constexpr (N == 0) return 0.0f;
  else return v[N - 1] + sum<N - 1>(v);
}
KERNEL {
  float v[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  out[0] = Fact<5>::value;
  out[1] = fib<7>();
  out[2] = Log2<64>::value;
  out[3] = sum<4>(v);
}
""",
        [120, 13, 6, 10],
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
