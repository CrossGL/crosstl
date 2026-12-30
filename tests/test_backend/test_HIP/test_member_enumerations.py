"""Unscoped enumerations that a structure of a HIP or CUDA program declares."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

KERNEL = '%s\nextern "C" __global__ void k(int* o) { %s }'
CALLER = """
float* o;
void compute_main() { int v[2] = {0, 0}; k(v); o[0] = v[0]; o[1] = v[1]; }
"""
METHOD = (
    "struct S { int a = 1; enum { B, C = 6 }; __device__ int f() { return C + a; } };"
)
CALL = "S s{}; o[0] = s.f();"

# What the program declares, the body of the kernel, and the two values it stores.
CASES = {
    "member function": (METHOD, CALL + "o[1] = S::C;", [7, 6]),
    "constant of the program with the name": (
        "constexpr int C = 20;" + METHOD,
        CALL + "o[1] = C;",
        [7, 20],
    ),
    "enumerator of the program with the name": (
        "enum { C = 20 };" + METHOD,
        CALL + "o[1] = C + S::C;",
        [7, 26],
    ),
    "local variable with the name": (
        "struct S { int a = 1; enum { C = 6 }; __device__ int f() { int C = 9; return C + a; } };",
        CALL,
        [10, 0],
    ),
    "field": (
        "struct S { enum E { B = 2, C = 6 }; E e; __device__ int f() { return e == C ? 1 : 2; } };",
        "S s; s.e = S::C; o[0] = s.e; o[1] = s.f();",
        [6, 1],
    ),
    "parameter": (
        "struct S { int a = 1; enum E { B, C = 6 }; __device__ int f(E e) { return e == C ? 5 : 4; } };",
        "S s{}; o[0] = s.f(S::C); o[1] = s.f(S::B);",
        [5, 4],
    ),
    "array size": (
        "struct S { enum { N = 4 }; int v[N]; };",
        "S s; s.v[3] = 7; int w[S::N]; w[3] = 8; o[0] = s.v[3] + w[3]; o[1] = sizeof(s.v) / sizeof(int);",
        [15, 4],
    ),
    "initial value of a field": (
        "struct S { enum { B, C = 6 }; int b = C + 1; };",
        "S s{}; o[0] = s.b;",
        [7, 0],
    ),
    "case label": (
        "struct S { int a = 1; enum { B = 1, C = 6 }; "
        "__device__ int f(int x) { switch (x) { case B: return 10; case C: return 20; } return 0; } };",
        "S s{}; o[0] = s.f(1); o[1] = s.f(6);",
        [10, 20],
    ),
    "two structures": (
        "struct S { int a = 1; enum { C = 6 }; __device__ int f() { return C; } }; "
        "struct T { int a = 1; enum { C = 9 }; __device__ int f() { return C; } };",
        "S s{}; T t{}; o[0] = s.f(); o[1] = t.f();",
        [6, 9],
    ),
    "static member function": (
        "struct S { enum { B, C = 6 }; static __device__ int f() { return C; } };",
        "o[0] = S::f();",
        [6, 0],
    ),
    "template": (
        "template <int M> struct S { enum { N = M * 2 }; int v[N]; __device__ int f() { return v[N - 1] + N; } };",
        "S<2> s; s.v[3] = 5; o[0] = s.f(); o[1] = S<3>::N;",
        [9, 6],
    ),
    "initial values that name constants": (
        "constexpr int M = 4; struct T { int q; enum { C = 7 }; }; "
        "struct S { int a = 1; enum { X = M * 2, Y, C = T::C + X }; __device__ int f() { return C * 10 + Y; } };",
        CALL,
        [159, 0],
    ),
    "negative": (
        "struct S { int a = 1; enum { B = -7 / 3, C = -4, D }; "
        "__device__ int f(int x) { return x - C + -C + ~C + x * D + B - -C; } };",
        "S s{}; o[0] = s.f(3); o[1] = -S::C;",
        [-1, 4],
    ),
    "above INT_MAX": (
        "struct S { int a = 1; enum { F = 1, C = 0xF0000000 }; __device__ int f() { return (C >> 4) >> 20; } };",
        CALL + "o[1] = S::C >> 28;",
        [240, 15],
    ),
}
# The CUDA importer does not read these.
HIP_CASES = {
    "type and field in one declaration": (
        "struct S { int a; enum E { B = 2, C = 6 } e; __device__ int f() { return e == C ? 1 : 2; } };",
        "S s{1, S::C}; o[0] = s.e; o[1] = s.f();",
        [6, 1],
    ),
    "base": (
        "struct S { enum { B, C = 6 }; int a = 1; }; struct T : S { __device__ int f() { return C + a; } };",
        "T t{}; o[0] = t.f(); o[1] = T::C;",
        [7, 6],
    ),
}


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "extension, before, body, expected",
    [
        pytest.param(extension, *case, id=f"{extension}-{name}")
        for extension, cases in (("cu", CASES), ("hip", CASES | HIP_CASES))
        for name, case in cases.items()
    ],
)
def test_the_constants_of_a_structure_have_their_values(
    tmp_path, target, extension, before, body, expected
):
    path = tmp_path / f"program.{extension}"
    path.write_text(KERNEL % (before, body), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert run_on_host(tmp_path, code + CALLER, {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "slang", "wgsl"])
def test_other_targets_read_the_constant(tmp_path, target):
    path = tmp_path / "program.hip"
    path.write_text(KERNEL % ("constexpr int C = 20;" + METHOD, CALL), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"\b6 \+ ", code)
