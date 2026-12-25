"""CUDA and HIP templates that choose their code with ``<type_traits>``, and functions of the ``std`` namespace."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCES = (".cu", ".hip")

TRAITS = """
#include <type_traits>
template <class T> __device__ typename std::enable_if<std::is_integral<T>::value, T>::type
half_of(T v) { return v >> 1; }
template <class T> __device__ typename std::enable_if<!std::is_integral<T>::value, T>::type
half_of(T v) { return v * T(0.5); }
template <class T, typename = std::enable_if_t<std::is_integral<T>::value>>
__device__ T third(T v) { return v / 3; }
template <typename T> __device__ T twice_or_square(T x) {
    if constexpr (std::is_same_v<T, float>) return x * x; else return x + x;
}
template <typename T> __device__ std::conditional_t<std::is_same_v<T, float>, int, float>
other(T x) { return x; }
__global__ void run(float* a, int* b) {
    a[0] = half_of(a[0]);
    a[1] = twice_or_square(a[1]);
    a[2] = other(3) / 2;
    b[0] = half_of(b[0]);
    b[1] = twice_or_square(b[1]);
    b[2] = other(2.5f) / 2 + third(10);
}
"""

STANDARD = """
namespace lib = cuda::std;
__global__ void run(float* a, const float* b) {
    a[0] = std::min(b[0], 1.0f) + std::max<float>(b[0], 2);
    a[1] = std::abs(b[1]) + lib::max(b[1], -8.0f);
    a[2] = std::copysign(b[0], b[1]) + ::std::trunc(b[2]);
    a[3] = std::fma(b[0], b[1], b[2]);
}
"""

OWN_NAMESPACE = """
namespace mine { __device__ float min(float a, float b) { return a - b; } }
__global__ void run(float* a, const float* b) { a[0] = mine::min(b[0], b[1]); }
"""

FUNCTORS = """
template <class T> struct Plus { __device__ T operator()(T a, T b) const { return a + b; } };
struct Scale {
    float by;
    __device__ Scale(float given) : by(given) {}
    __device__ float operator()(float a) const { return a * by; }
};
template <class Op, class T> __device__ T apply(T a, T b) { return Op()(a, b); }
__global__ void run(float* a, const float* b) {
    a[0] = apply<Plus<float>>(b[0], b[1]);
    a[1] = Plus<float>{}(b[1], b[2]);
    a[2] = Scale(3.0f)(b[2]);
}
"""


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_traits_choose_the_code_of_an_instance(tmp_path, target, suffix):
    a, b = kernel_values(
        tmp_path,
        TRAITS,
        target,
        [("f", [5.0, 3.0, 0.0]), ("i", [5, 3, 0])],
        1,
        suffix=suffix,
    )
    assert a == [2.5, 9.0, 1.5]
    assert b == [2, 6, 4]


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_standard_functions_are_the_device_functions(tmp_path, target, suffix):
    a, _ = kernel_values(
        tmp_path,
        STANDARD,
        target,
        [("f", [0.0] * 4), ("f", [3.0, -4.0, 2.5])],
        1,
        suffix=suffix,
    )
    assert a == [4.0, 0.0, -1.0, -9.5]


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_function_of_another_namespace_keeps_its_meaning(tmp_path, target, suffix):
    a, _ = kernel_values(
        tmp_path,
        OWN_NAMESPACE,
        target,
        [("f", [0.0]), ("f", [3.0, 5.0])],
        1,
        suffix=suffix,
    )
    assert a == [-2.0]


@pytest.mark.parametrize("suffix", SOURCES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_unnamed_function_objects_are_called(tmp_path, target, suffix):
    a, _ = kernel_values(
        tmp_path,
        FUNCTORS,
        target,
        [("f", [0.0] * 3), ("f", [1.0, 2.0, 4.0])],
        1,
        suffix=suffix,
    )
    assert a == [3.0, 6.0, 12.0]


@pytest.mark.parametrize("suffix", SOURCES)
def test_unnamed_template_parameters_stay_out_of_names(tmp_path, suffix):
    path = tmp_path / f"run{suffix}"
    path.write_text(TRAITS)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "third_int(" in code
    assert "enable_if" not in code
