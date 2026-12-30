"""Aliases that CUDA and HIP functions declare, where a use of them is written outside of the function."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

DECLARED = """#include <type_traits>
struct H { int v; };
struct Box { int v; __device__ int low(int x) const { using W = unsigned char; W y = x; return y + v; } };
using Byte = int;
template <class T> __device__ int width(T x) { return (int)sizeof(T) + (int)x * 0; }
template <class T, class U> __device__ int same(T x) { return std::is_same<T, U>::value ? 1 : 0; }
template <class T, int N> struct Vec { T v[N]; };
template <class T> __device__ T largest() { return (T)-1; }
"""
# The statements of a kernel, and what it stores in ``o[0]``.
PROGRAMS = {
    # Lambda expressions.
    "a parameter": (
        "using W = short; auto f = [](W x) { return (int)sizeof(x); }; o[0] = f(1);",
        2,
    ),
    "a parameter with another meaning in the program": (
        "using Byte = unsigned char; auto f = [](Byte x) { return (int)x; }; o[0] = f(257);",
        1,
    ),
    "a parameter named like a structure": (
        "using H = int; auto f = [](H x) { return x + 1; }; o[0] = f(1);",
        2,
    ),
    "a result": (
        "using W = unsigned char; auto f = [](int x) -> W { return x; }; o[0] = f(257);",
        1,
    ),
    "a local variable": (
        "using W = unsigned char; auto f = [](int x) { W y = x; return (int)y; }; o[0] = f(257);",
        1,
    ),
    "a cast": (
        "using W = unsigned char; auto f = [&](int x) { return (W)x + W(x) + W{2}; }; o[0] = f(257);",
        4,
    ),
    "a size": (
        "using W = short; auto f = [](int x) { return x + (int)sizeof(W); }; o[0] = f(1);",
        3,
    ),
    "a typedef": (
        "typedef unsigned char W; auto f = [](W x) { return (int)x; }; o[0] = f(257);",
        1,
    ),
    "a pointer": (
        "typedef int* P; int n = 3; auto f = [](P p) { *p += 1; }; f(&n); o[0] = n;",
        4,
    ),
    "a constant pointer": (
        "typedef int* P; int n = 3; auto f = [](const P p) { *p += 1; }; f(&n); o[0] = n;",
        4,
    ),
    "a reference": (
        "using R = int&; int n = 3; auto f = [](R r) { r += 1; }; f(n); o[0] = n;",
        4,
    ),
    "an array in it": (
        "typedef int A[3]; auto f = [](int x) { A a = {1, 2, 3}; return a[x]; }; o[0] = f(2);",
        3,
    ),
    "a structure": (
        "using W = H; auto f = [](W w) { return w.v; }; o[0] = f(H{5});",
        5,
    ),
    "an alias in it": (
        "using W = short; auto f = [](int x) { using V = W; V y = x; return (int)sizeof(y); }; o[0] = f(1);",
        2,
    ),
    "a lambda expression in it": (
        "using W = unsigned char; auto f = [](W x) { auto g = [](W y) { return y + 1; }; return g(x); }; o[0] = f(257);",
        2,
    ),
    "a member function": ("Box b{1}; o[0] = b.low(257);", 2),
    # Function templates.
    "a deduced argument": ("using W = short; W x = 1; o[0] = width(x);", 2),
    "a deduced argument named like a structure": (
        "using H = short; H x = 1; o[0] = width(x);",
        2,
    ),
    "a deduced type": (
        "using W = short; W x = 1; o[0] = same<W, short>(x) + 2 * same<short, W>(x);",
        3,
    ),
    "an explicit argument": ("using W = unsigned char; o[0] = largest<W>();", 255),
    "an argument of an argument": (
        "using W = short; Vec<W, 3> v; v.v[0] = 1; o[0] = (int)sizeof(v) + v.v[0] * 0;",
        6,
    ),
    "two words": ("typedef unsigned int W; W x = 1; o[0] = same<W, unsigned>(x);", 1),
    "an auto variable": ("using W = short; W x = 1; auto y = x; o[0] = width(y);", 2),
    # What the name means depends on the place.
    "a type that is hidden behind it": (
        "using W = H; { using H = int; W x = {4}; H y = 2; o[0] = x.v + y; }",
        6,
    ),
    "an alias of an alias that is hidden": (
        "using A = short; using B = A; { using A = long long; B x = 1; o[0] = width(x); }",
        2,
    ),
    "blocks": (
        "int s = 0; { using W = short; W x = 1; s += width(x); } { using W = long long; W x = 1; s += 10 * width(x); } o[0] = s;",
        82,
    ),
    "the alias of the program again": (
        "int s = 0; { using Byte = short; Byte x = 1; s += width(x); } Byte y = 1; o[0] = s + 10 * width(y);",
        42,
    ),
    "a loop": (
        "int s = 0; for (int i = 0; i < 2; ++i) { using W = short; W x = i; s += width(x); } o[0] = s;",
        4,
    ),
    "labels": (
        "switch (o[1]) { case 5: using W = short; o[0] = 7; break; default: W x = 1; o[0] = width(x); }",
        2,
    ),
    "a variable with the name": (
        "using W = short; { int W = 5; o[0] = W + width(W); }",
        9,
    ),
    "a member with the name": (
        "struct M { int W; }; using W = short; M m; m.W = 5; W x = 1; o[0] = m.W + width(x);",
        7,
    ),
}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("body, expected", PROGRAMS.values(), ids=PROGRAMS)
def test_an_alias_means_its_type_wherever_the_code_goes(
    tmp_path, body, expected, suffix
):
    path = tmp_path / f"program{suffix}"
    path.write_text(
        f'{DECLARED}extern "C" __global__ void k(int* o) {{ {body} }}', encoding="utf-8"
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += (
        "\nfloat* o;\nvoid compute_main() { int v[2] = {0, 0}; k(v); o[0] = v[0]; }\n"
    )
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [expected]
