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


# A parameter by value of an array type is a pointer to the first element ([dcl.fct]p5, [temp.deduct.call]p2).
ARRAYS_DECLARED = """#include <type_traits>
template <class T> __device__ int width(T x) { return (int)sizeof(T); }
template <class T> __device__ int whole(const T& x) { return (int)sizeof(T) + 10 * (int)sizeof(x); }
template <class T> __device__ int both(T x) { return 10 * (int)sizeof(T) + (int)sizeof(x); }
template <class T> __device__ int element(T x) { return 10 * (int)sizeof(x[0]) + x[1]; }
template <class T> __device__ int passed_on(T x) { return width(x) + x[2]; }
template <class T> __device__ int through_a_copy(T x) { T y = x; y[1] = 7; return x[1]; }
template <class T> __device__ void set(T x) { x[1] = 7; }
template <class T> __device__ int sizer(const T& x) { return (int)sizeof(x); }
template <class T> __device__ int sizer_of_type(T& x) { return (int)sizeof(T); }
template <class T> __device__ int from_a_value(T x) { return 10 * sizer(x) + width(x); }
template <class T> __device__ int from_a_reference(const T& x) { return 10 * sizer(x) + width(x); }
template <class T> __device__ int kind(T x) {
    return std::is_same<T, const short*>::value ? 2 : std::is_same<T, short*>::value ? 1 : 0;
}
template <class T> __device__ int set_pointer(T y, T z) { y = z; return (int)y[0]; }
template <class T> __device__ int set_element(T y, T z) { y[0] = z[0]; return (int)y[0]; }
__device__ int plain_pointer(short y[3], short z[3]) { y = z; y[1] = 9; return (int)y[0]; }
__device__ int next_element(short y[3]) { ++y; y[0] = 8; return (int)y[1]; }
__device__ int through_its_address(short y[3]) { short** q = &y; (*q)++; return (int)y[0]; }
__device__ int set_rows(short y[2][3], short z[2][3]) { y = z; return (int)y[1][0]; }
__device__ int kinds(short x[3], const short y[3]) { return 10 * kind(x) + kind(y); }
__device__ int plain(short x[3]) { return (int)sizeof(x); }
__device__ int hidden(short x[3]) { int s = 10 * (int)sizeof(x); { short x[3] = {1, 2, 3}; s += (int)sizeof(x); } return s; }
struct P {
    template <class T> __device__ int size(T x) const { return (int)sizeof(T) + x[1]; }
};
struct Q {
    __device__ int plain(short x[3]) const { return (int)sizeof(x) + x[1]; }
};
"""
ARRAYS = {
    "a template": ("o[0] = width(a);", 8),
    "a template that takes a reference": ("o[0] = whole(a);", 66),
    "a template with the type given": ("o[0] = both<W>(a);", 68),
    "two lengths": (
        "using V = short[4]; V b = {4, 5, 6, 7}; o[0] = width(a) + both(b);",
        96,
    ),
    "an array and a pointer": ("short* p = a; o[0] = width(a) + both(p);", 96),
    "two dimensions": (
        "using M = short[2][3]; M m = {{1, 2, 3}, {4, 5, 6}}; o[0] = both(m);",
        88,
    ),
    "a constant array": ("const W c = {1, 2, 3}; o[0] = both(c);", 88),
    "an element": ("o[0] = element(a);", 22),
    "a template that passes it on": ("o[0] = passed_on(a);", 11),
    "a copy of the pointer": ("o[0] = through_a_copy(a);", 7),
    "a template that writes it": ("set(a); o[0] = a[1];", 7),
    "a function": ("o[0] = plain(a);", 8),
    "a function with another one in a block": ("o[0] = hidden(a);", 86),
    "a member template": ("P p; o[0] = p.size(a);", 10),
    "a member function": ("Q q; o[0] = q.plain(a);", 10),
    "a lambda expression": (
        "auto f = [](W y) { return (int)sizeof(y); }; o[0] = f(a);",
        8,
    ),
    "a lambda expression that takes any type": (
        "auto f = [](auto y) { return (int)sizeof(y); }; o[0] = f(a);",
        8,
    ),
    "a lambda expression that takes a reference": (
        "auto f = [](const W& y) { return (int)sizeof(y); }; o[0] = f(a);",
        6,
    ),
    "a lambda expression that writes it": (
        "auto f = [](W& y) { y[1] = 7; }; f(a); o[0] = a[1];",
        7,
    ),
    "a lambda expression that captures it": (
        "auto f = [&](int i) { return 10 * sizer(a) + width(a) + 0 * i; }; o[0] = f(1);",
        68,
    ),
    "a reference passed by value": ("W& p = a; o[0] = width(p);", 8),
    "a reference passed by reference": ("W& p = a; o[0] = sizer(p);", 6),
    "a value passed on both ways": ("o[0] = from_a_value(a);", 88),
    "a reference passed on both ways": ("o[0] = from_a_reference(a);", 68),
    "a lambda expression that passes a value on": (
        "auto f = [](W y) { return 10 * sizer(y) + sizer_of_type(y); }; o[0] = f(a);",
        88,
    ),
    "a lambda expression that passes a reference on": (
        "auto f = [](W& y) { return 10 * sizer(y) + width(y); }; o[0] = f(a);",
        68,
    ),
    "constant elements": (
        "const W b = {4, 5, 6}; o[0] = 10 * kind(b) + kind(a);",
        21,
    ),
    "a pointer to constant elements": (
        "const W b = {4, 5, 6}; const short* q = b; short* r = a; o[0] = 10 * kind(q) + kind(r);",
        21,
    ),
    "constant elements passed on": ("o[0] = kinds(a, a);", 12),
    "a template that changes the pointer": (
        "W b = {4, 5, 6}; int x = set_pointer(a, b); o[0] = 10 * x + a[0];",
        41,
    ),
    "a template that changes an element": (
        "W b = {4, 5, 6}; int x = set_element(a, b); o[0] = 10 * x + a[0];",
        44,
    ),
    "a function that changes the pointer": (
        "W b = {4, 5, 6}; int x = plain_pointer(a, b); o[0] = 100 * x + 10 * a[1] + b[1];",
        429,
    ),
    "a function that moves the pointer": (
        "int x = next_element(a); o[0] = 10 * x + a[1];",
        38,
    ),
    "a function that takes its address": ("o[0] = through_its_address(a);", 2),
    "a function that changes a pointer to rows": (
        "short m[2][3] = {{1, 2, 3}, {4, 5, 6}}, n[2][3] = {{7, 8, 9}, {10, 11, 12}};"
        " int x = set_rows(m, n); o[0] = 10 * x + m[0][0];",
        101,
    ),
    "a lambda expression that changes the pointer": (
        "W b = {4, 5, 6}; auto f = [](W y, W z) { y = z; return (int)y[0]; }; int x = f(a, b); o[0] = 10 * x + a[0];",
        41,
    ),
    "a lambda expression that moves the pointer": (
        "auto f = [](W y) { ++y; return (int)y[1]; }; o[0] = f(a);",
        3,
    ),
    "the address of a parameter": (
        "auto f = [](W y) { return (int)sizeof(*&y); }; o[0] = f(a);",
        8,
    ),
    "the address of a reference": (
        "auto f = [](W& y) { return (int)sizeof(*&y); }; o[0] = f(a);",
        6,
    ),
}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("body, expected", PROGRAMS.values(), ids=PROGRAMS)
def test_an_alias_means_its_type_wherever_the_code_goes(
    tmp_path, body, expected, suffix
):
    assert _stored(tmp_path, DECLARED, body, suffix) == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("body, expected", ARRAYS.values(), ids=ARRAYS)
def test_an_array_by_value_is_a_pointer(tmp_path, body, expected, suffix):
    body = f"using W = short[3]; W a = {{1, 2, 3}}; {body}"
    assert _stored(tmp_path, ARRAYS_DECLARED, body, suffix) == expected


REDIRECT = """template <class T> __device__ void redirect(T& p, T q) { p = q; }
"""
FIRST = """__device__ int first(short y[3], short z[3]) { redirect(y, z); return (int)y[0]; }
"""
POINTERS = (
    "short* p = &a[0]; short* q = &b[0]; redirect(p, q); o[0] = 10 * p[0] + a[0];"
)

# A pointer by reference: ``(before the kernel, in it, after it, what it stores)``.
REFERENCES = {
    "no other caller": ("", POINTERS, "", 41),
    "after a function with array parameters": (FIRST, POINTERS, "", 41),
    "before a function with array parameters": ("", POINTERS, FIRST, 41),
    "an array parameter": (FIRST, "int x = first(a, b); o[0] = 10 * x + a[0];", "", 41),
    "a template": (
        "template <class T> __device__ int f(T y, T z) { redirect(y, z); return (int)y[0]; }\n",
        "int x = f(a, b); o[0] = 10 * x + a[0];",
        "",
        41,
    ),
    "a function": (
        "__device__ void second(short*& p, short* q) { p = q; }\n"
        "__device__ int g(short y[3], short z[3]) { second(y, z); y[1] = 9; return (int)y[0]; }\n",
        "int x = g(a, b); o[0] = 100 * x + 10 * a[1] + b[1];",
        "",
        429,
    ),
    "a lambda expression": (
        "",
        "auto f = [](W y, W z) { redirect(y, z); return (int)y[0]; }; int x = f(a, b); o[0] = 10 * x + a[0];",
        "",
        41,
    ),
    "a captured parameter": (
        "__device__ int g(short y[3]) { auto f = [&]() { ++y; }; f(); return (int)y[0]; }\n",
        "int x = g(a); o[0] = 10 * x + a[0];",
        "",
        21,
    ),
}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "before, body, after, expected", REFERENCES.values(), ids=REFERENCES
)
@pytest.mark.parametrize(
    "array",
    ["W a = {1, 2, 3}, b = {4, 5, 6};", "short a[3] = {1, 2, 3}, b[3] = {4, 5, 6};"],
    ids=["alias", "plain"],
)
def test_a_pointer_by_reference_is_the_callers(
    tmp_path, array, before, body, after, expected, suffix
):
    body = f"using W = short[3]; {array} {body}"
    assert _stored(tmp_path, REDIRECT + before, body, suffix, after) == expected


def _stored(tmp_path, declared, body, suffix, after=""):
    """What a kernel with the statements ``body`` stores in ``o[0]``."""
    path = tmp_path / f"program{suffix}"
    path.write_text(
        f'{declared}extern "C" __global__ void k(int* o) {{ {body} }}\n{after}',
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += (
        "\nfloat* o;\nvoid compute_main() { int v[2] = {0, 0}; k(v); o[0] = v[0]; }\n"
    )
    return run_on_host(tmp_path, code, {"o": [-1]})["o"][0]
