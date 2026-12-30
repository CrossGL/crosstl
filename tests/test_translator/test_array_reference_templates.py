"""Metal function templates that take an array by reference and deduce its length."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HELPERS = """#include <metal_stdlib>
using namespace metal;
constant int COUNT = 5;
constant float table[3] = {1, 2, 4};
struct Row { float v[4]; };
template <typename T, int N>
T total(thread const T (&x)[N]) { T s = 0; for (int i = 0; i < N; ++i) s += x[i]; return s; }
template <int N>
void fill(thread float (&x)[N], float v) { for (int i = 0; i < N; ++i) x[i] = v + i; }
template <uint N>
float last(constant float (&x)[N]) { return x[N - 1]; }
template <typename T, int N, int M>
T corner(thread T (&x)[N][M]) { return x[N - 1][M - 1]; }
template <typename T, int N>
bool same(thread T (&x)[N], thread T (&y)[N]) { return x[N - 1] == y[N - 1]; }
"""


def _program(body, buffers=""):
    return (
        HELPERS
        + "kernel void k(device float* o [[buffer(0)]]"
        + buffers
        + ", uint id [[thread_position_in_grid]]) {\n"
        + body
        + "\n}\n"
    )


CASES = {
    "declared": ("float a[4]; fill(a, 1.0f); o[0] = total(a);", 1 + 2 + 3 + 4),
    "initialized": ("int z[] = {1, 2, 3}; o[0] = total(z);", 6),
    "later name": ("float a[2] = {1, 2}, b[3] = {4, 5, 6}; o[0] = total(b);", 15),
    "local constant": (
        "constexpr int size = 2; int q[size] = {7, 8}; o[0] = total(q);",
        15,
    ),
    "program constant": ("int c[COUNT] = {9}; c[4] = 1; o[0] = total(c);", 10),
    "member": ("Row r = {{1, 2, 3, 5}}; o[0] = total(r.v);", 11),
    "rows": (
        "float2 m[2][3] = {{float2(1), float2(2), float2(3)}, {float2(4), float2(5), float2(6)}};"
        "int n[1][4] = {{1, 2, 3, 9}}; o[0] = corner(m).y * 10 + corner(n);",
        69,
    ),
    "one row": ("int n[2][3] = {{1, 2, 3}, {4, 5, 6}}; o[0] = total(n[1]);", 15),
    "hidden name": (
        "float a[4] = {1, 1, 1, 1}; { float a[2] = {5, 6}; o[0] = total(a); } o[0] += total(a);",
        15,
    ),
    "table": ("o[0] = last(table);", 4),
    "two arrays": (
        "int x[2] = {1, 7}, y[2] = {2, 7}; o[0] = same(x, y) ? 3 : 4;",
        3,
    ),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_length_is_the_one_of_the_array(tmp_path, target, name):
    body, expected = CASES[name]
    (written,) = kernel_values(tmp_path, _program(body), target, [("f", [0.0])], 1)
    assert written == [expected]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_buffer_and_a_table_of_the_program(tmp_path, target):
    source = _program(
        "o[0] = last(table) * 10 + last(held);",
        ", constant float (&held)[2] [[buffer(1)]]",
    )
    written, _held = kernel_values(
        tmp_path, source, target, [("f", [0.0]), ("f", [3.0, 5.0])], 1
    )
    assert written == [45.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_inner_array_hides_one_of_another_type(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
template <typename T>
T sum(thread const T* x, int n) { T s = 0; for (int i = 0; i < n; ++i) s += x[i]; return s; }
kernel void k(device float* o [[buffer(0)]], uint id [[thread_position_in_grid]]) {
  int a[4] = {1, 2, 3, 4};
  { float a[2] = {5, 6}; o[0] = sum(a, 2); }
  o[1] = sum(a, 4);
}
"""
    (written,) = kernel_values(tmp_path, source, target, [("f", [0.0] * 2)], 1)
    assert written == [11.0, 10.0]


def test_metal_output_names_the_length(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(_program("float a[4]; fill(a, 1.0f); o[0] = total(a);"))
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "x[4]" in code
    assert "template" not in code
