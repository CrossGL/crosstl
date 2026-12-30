"""Metal functions with a reference or pointer to an array that has no name."""

import pytest

from crosstl.backend.Metal.unnamed_array_parameters import name_array_parameters
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LENGTHS = """#include <metal_stdlib>
using namespace metal;
template <typename T, int N> constexpr int count(const constant T (&)[N]) { return N; }
template <typename T, size_t N> constexpr size_t extent_of(thread const T (&)[N], int scale = 1) { return N * scale; }
constant float t[5] = {1, 2, 3, 4, 5};
constexpr constant int n = count(t);
kernel void run(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  float a[n] = {1};
  int b[7] = {0};
  float t2[count<float>(t) - 2] = {3};
  o[0] = count(t); o[1] = extent_of(a) + a[0]; o[2] = extent_of(b, 2) + b[id]; o[3] = extent_of(t2) * 10 + t2[0];
}
"""


@pytest.mark.parametrize("target", [name for name in VALUE_TARGETS if name != "rust"])
def test_length_of_an_unnamed_array(tmp_path, target):
    values = kernel_values(tmp_path, LENGTHS, target, [("f", [0] * 4)], 1)[0]
    assert list(values) == [5, 6, 14, 33]


def test_a_named_array_that_the_function_reads_is_no_number(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
template <typename T, int N> constexpr T last(const constant T (&v)[N]) { return v[N - 1]; }
template <typename T, int N> constexpr int count(const constant T (&v)[N]) { return N; }
constant int t[4] = {1, 2, 3, 9};
kernel void run(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  int t2[2] = {5, 6};
  o[0] = last(t); o[1] = count(t) + t2[id];
}
"""
    values = kernel_values(tmp_path, source, "vulkan", [("f", [0] * 2)], 1)[0]
    assert list(values) == [9, 9]


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "int f(constant float (&)[3], int n) { return n; }",
            "int f(constant float (&unnamed_array_0)[3], int n) { return n; }",
        ),
        (
            "int f(vec<float, 2> v, thread int (*)[4], thread int (& )[2]);",
            "int f(vec<float, 2> v, thread int (*unnamed_array_0)[4], thread int (& unnamed_array_1)[2]);",
        ),
        (
            "auto f(thread T (&&)[N]) -> int { return unnamed_array_0; }",
            "auto f(thread T (&&unnamed_array_1)[N]) -> int { return unnamed_array_0; }",
        ),
    ],
)
def test_parameter_gets_a_name(source, expected):
    assert name_array_parameters(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "int f(int a) { return ((device int (*)[4])p)[1][2]; }",
        "int f(int a) { return g(reinterpret_cast<device int (*)[4]>(p)); }",
        "int f(int a) { return sizeof(float (&)[3]); }",
        "int f(is_same<T, float (&)[3]> tag) { return 1; }",
        "// int f(constant float (&)[3]);\n",
    ],
)
def test_other_declarators_stay(source):
    assert name_array_parameters(source) == source
