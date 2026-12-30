"""Writes through a local reference to a part of a reference parameter, in CUDA and HIP (C++17 [dcl.ref]).

The expected values are those of the same C++ program compiled with GCC.
"""

import pytest

import crosstl
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SUFFIXES = (".cu", ".hip")
PROGRAM = """
struct Inner { int m; int v[2]; };
struct Outer { int n; int a[2]; Inner in; METHOD
  __device__ int& at(int i) { return a[i]; } };
DECLARATIONS
__global__ void compute_main(float* o) {
  Outer x{1, {2, 3}, {4, {5, 6}}}; Outer y{7, {8, 9}, {1, {2, 3}}}; int z = 3;
  BODY
  o[0] = x.n; o[1] = x.a[0]; o[2] = x.a[1]; o[3] = x.in.m; o[4] = x.in.v[0]; o[5] = x.in.v[1]; o[6] = y.n; o[7] = z;
}
"""
CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
BEFORE = {"n": 1, "a0": 2, "a1": 3, "m": 4, "v0": 5, "v1": 6, "y": 7, "z": 3}
# Statements that write a part of ``n``, ``a`` and ``in``, and what they leave there.
WRITES = {
    "int& r = n; r = 70;": {"n": 70},
    "auto& r = n; r += 70;": {"n": 71},
    "auto&& r = n; ++r; r++;": {"n": 3},
    "int& r(n); r = 70;": {"n": 70},
    "int& r{n}; r = 70;": {"n": 70},
    "int& r = a[1]; r = 70;": {"a1": 70},
    "int& r = in.m; r = 70;": {"m": 70},
    "Inner& r = in; r.v[1] = 70;": {"v1": 70},
    "Inner& q = in; int& r = q.m; r = 70;": {"m": 70},
    "int& r = n > 0 ? a[0] : a[1]; r = 70;": {"a0": 70},
    "(n > 0 ? a[0] : a[1]) = 70;": {"a0": 70},
    "if (n > 0) { int& r = n; r = 70; }": {"n": 70},
    "for (int i = 0; i < 2; ++i) { int& r = a[i]; r = 70 + i; }": {"a0": 70, "a1": 71},
    "for (int& r : a) r = 70;": {"a0": 70, "a1": 70},
    "for (auto& r : in.v) r += 70;": {"v0": 75, "v1": 76},
    "int& r = a[0]; int& s = a[1]; int t = r; r = s; s = t;": {"a0": 3, "a1": 2},
    "int& r = n; int* p = &r; *p = 70;": {"n": 70},
}
# Functions and statements in the kernel that call them.
CALLS = {
    "scalar parameter": (
        "__device__ void g(int& q) { int& r = q; r = 70; }",
        "g(x.n);",
        {"n": 70},
    ),
    "array parameter": (
        "__device__ void g(int (&q)[2]) { int& r = q[1]; r = 70; }",
        "g(x.a);",
        {"a1": 70},
    ),
    "template": (
        "template <typename T> __device__ void g(T& q, int i) { auto& r = q[i]; r = 70; }",
        "g(x.a, 1);",
        {"a1": 70},
    ),
    "two parameters": (
        "__device__ void g(Outer& p, Outer& q) { int& r = p.n > q.n ? p.n : q.n; r = 70; }",
        "g(x, y);",
        {"y": 70},
    ),
    "a choice that a write changes": (
        "__device__ void g(int& p, int& q) { int& r = p > 0 ? p : q; r = 0; r = 70; }",
        "g(z, y.n);",
        {"z": 70},
    ),
    "a choice in braces that a write changes": (
        "__device__ void g(int& p, int& q) { int& r{p > 0 ? p : q}; r = 0; r = 70; }",
        "g(z, y.n);",
        {"z": 70},
    ),
    "a choice in a choice": (
        "__device__ void g(int& p, int& q) { int& r = p > 5 ? p : q > 5 ? q : p; r = 0; r = 70; }",
        "g(z, y.n);",
        {"y": 70},
    ),
    "a written choice": (
        "__device__ void g(int& p, int& q) { (p > 5 ? p : q > 5 ? q : p) = 70; }",
        "g(z, y.n);",
        {"y": 70},
    ),
    "a cast to a reference": (
        "__device__ void g(int& q) { int& r = static_cast<int&>(q); r = 70; }",
        "g(z);",
        {"z": 70},
    ),
    "names of other blocks": (
        "__device__ void g(int& p, int& q) { { int& r = p; q = r; } { int& r = q; r = 70; } { int r = 4; ++r; } }",
        "g(z, y.n);",
        {"y": 70},
    ),
    "a name that hides the reference": (
        "__device__ void g(int& p, int& q) { int& r = p; { int& r = q; r = 70; } r += 67; }",
        "g(z, y.n);",
        {"y": 70, "z": 70},
    ),
    "whole parameters": (
        "__device__ void g(Outer& p, Outer& q) { Outer& r = p.n > q.n ? p : q; r.n = 70; }",
        "g(x, y);",
        {"y": 70},
    ),
    "call in between": (
        "__device__ void h(int& q) { int& r = q; r = 70; }\n"
        "__device__ void g(Outer& q) { h(q.in.m); }",
        "g(x);",
        {"m": 70},
    ),
    "element from a member function": (
        "__device__ void g(Outer& q) { int& r = q.at(1); r = 70; }",
        "g(x);",
        {"a1": 70},
    ),
    "alias of a reference type": (
        "using Ref = int&; __device__ void g(Outer& q) { Ref r = q.n; r = 70; }",
        "g(x);",
        {"n": 70},
    ),
    "lambda": ("", "auto g = [&]() { int& r = x.n; r = 70; }; g();", {"n": 70}),
    "lambda with a named capture": (
        "",
        "auto g = [&z]() { auto& r = z; r = 70; }; g();",
        {"z": 70},
    ),
    "lambda with a chain": (
        "",
        "auto g = [&]() { Inner& q = x.in; int& r = q.m; r = 70; }; g();",
        {"m": 70},
    ),
    "lambda with a loop": (
        "",
        "auto g = [&]() { for (int& r : x.a) r = 70; }; g();",
        {"a0": 70, "a1": 70},
    ),
    "lambda with a choice in a choice": (
        "",
        "auto g = [&]() { int& r = z > 4 ? z : y.n > 3 ? y.n : z; r = 70; }; g();",
        {"y": 70},
    ),
    "lambda that writes a choice": (
        "",
        "auto g = [&]() { (z > 4 ? z : x.n) = 70; }; g();",
        {"n": 70},
    ),
    "lambda with a cast to a reference": (
        "",
        "auto g = [&]() { int& r = static_cast<int&>(z); r = 70; }; g();",
        {"z": 70},
    ),
    "lambda with a name that hides a captured one": (
        "",
        "auto g = [&]() { { int z = 9; z++; } z = 70; }; g();",
        {"z": 70},
    ),
    "parentheses in the kernel": ("", "int& r(z); r = 70;", {"z": 70}),
}
# Programs that write a copy or nothing.
UNCHANGED = {
    "value parameter": (
        "__device__ void g(Outer q) { int& r = q.n; r = 70; }",
        "g(x);",
    ),
    "copy": ("__device__ void g(Outer& q) { auto r = q.n; r = 70; }", "g(x);"),
    "references that end before a variable with their name": (
        "__device__ void g(int& p, int& q) { { int& r = p; int t = r; } { int r = 4; ++r; } }",
        # Neither parameter is written, so the arguments may be the same object.
        "g(z, z);",
    ),
    "lambda with a reference that ends before a variable with its name": (
        "",
        "auto g = [&]() { { int& r = z; int t = r; } { int r = 4; ++r; } }; g();",
    ),
    "loop over copies": (
        "__device__ void g(Outer& q) { for (int r : q.a) r = 70; }",
        "g(x);",
    ),
}


def results(tmp_path, suffix, declarations, body, method=""):
    path = tmp_path / f"program{suffix}"
    source = PROGRAM.replace("DECLARATIONS", declarations).replace("METHOD", method)
    path.write_text(source.replace("BODY", body), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    buffers = {"result": [0.0] * len(BEFORE)}
    values = host.run_on_host(tmp_path, code + CALLER, buffers)["result"]
    return dict(zip(BEFORE, values))


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("statements", WRITES)
def test_a_member_function_writes_its_object(tmp_path, suffix, statements):
    method = f"__device__ void g() {{ {statements} }}"
    values = results(tmp_path, suffix, "", "x.g();", method)
    assert values == {**BEFORE, **WRITES[statements]}


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("place", CALLS)
def test_a_write_reaches_the_caller(tmp_path, suffix, place):
    declarations, body, changed = CALLS[place]
    values = results(tmp_path, suffix, declarations, body)
    assert values == {**BEFORE, **changed}


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("place", UNCHANGED)
def test_a_copy_does_not_reach_the_caller(tmp_path, suffix, place):
    assert results(tmp_path, suffix, *UNCHANGED[place]) == BEFORE


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_reference_that_is_only_read_passes_a_value(tmp_path, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(
        "__device__ int g(int& q) { int& r = q; return r + 1; }\n"
        "__global__ void k(int* o) { o[0] = g(o[1]); }",
        encoding="utf-8",
    )
    assert "inout" not in crosstl.translate(str(path), backend="cgl")
