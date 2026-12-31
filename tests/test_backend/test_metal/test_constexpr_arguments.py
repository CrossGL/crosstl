"""``constexpr`` functions called where a template or an array needs their value."""

import pytest

from tests.metal_case_helpers import CASE_TARGETS, check_cases

DECLARATIONS = """
constexpr int square(int n) { return n * n; }
constexpr int log2_of(int n) { int r = 0; while (n > 1) { n /= 2; r++; } return r; }
constexpr int factorial(int n) { return n < 2 ? 1 : n * factorial(n - 1); }
struct Sizes { static constexpr int next(int n) { return n + 1; } int q; };
template <int N> struct Array { float v[N]; };
template <int N> float number() { return float(N); }
template <int N> float filled() { Array<square(N)> a; a.v[N] = N; return a.v[N] + sizeof(a); }
constant int NINE = square(3);
"""
CASES = {
    "a structure": (
        "Array<square(2)> a; a.v[3] = 5; o[0] = a.v[3]; o[1] = sizeof(a);",
        [5, 16],
    ),
    "an array": (
        "float v[square(2)]; v[3] = 2; o[0] = v[3]; o[1] = sizeof(v);",
        [2, 16],
    ),
    "one type for equal values": (
        "Array<square(2)> a; Array<4> b; a.v[3] = 5; b = a; o[0] = b.v[3];",
        [5],
    ),
    "a function": ("o[0] = number<square(3)>();", [9]),
    "an argument that depends on a parameter": ("o[0] = filled<3>();", [39]),
    "a program constant": ("float v[NINE]; v[8] = 2; o[0] = v[8] + NINE;", [11]),
    "a constexpr local": (
        "constexpr int k = square(3) + 1; Array<k> a; a.v[9] = 3; o[0] = a.v[9] + k;",
        [13],
    ),
    "a function with a loop": (
        "Array<log2_of(16)> a; a.v[3] = 1; o[0] = a.v[3] + log2_of(1024);",
        [11],
    ),
    "a function that calls itself": (
        "Array<factorial(3)> a; a.v[5] = 1; o[0] = a.v[5] + factorial(5);",
        [121],
    ),
    "a static member function": (
        "Array<Sizes::next(3)> a; a.v[3] = 1; o[0] = a.v[3] + Sizes::next(1);",
        [3],
    ),
    "a static member function of a value": (
        "Sizes m; m.q = int(o[3]) + 1; o[0] = Sizes::next(m.q);",
        [2],
    ),
}


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_calls_have_their_values(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)
