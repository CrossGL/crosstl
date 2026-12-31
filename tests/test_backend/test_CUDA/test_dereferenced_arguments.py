"""Statements that call a function with a dereferenced pointer, ``f(*p);``, next to declarations such as ``T (*p);``."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

DECLARED = """struct S { int v; };
__device__ int seen = 0;
__device__ void mark(int x) { seen = seen * 10 + x; }
namespace ns { __device__ void mark_inner(int x) { seen = seen * 10 + x; } }
template <class T> __device__ void mark_any(T x) { seen = seen * 10 + (int)x; }
template <class F> __device__ void apply(F each, int* p) { each(*p); }
__device__ int* next(int* p, int i) { return p + i; }
"""
# The statements of a kernel that gets ``o = {3, 4}``, and what it stores in ``o[0]``.
CALLS = {
    "a function": ("mark(*p); o[0] = seen;", 3),
    "a parameter": ("mark(*o); o[0] = seen;", 3),
    "two statements": ("mark(*p); mark(*q); o[0] = seen;", 34),
    "a comma": ("mark(*p), mark(*q); o[0] = seen;", 34),
    "a function of a namespace": ("ns::mark_inner(*q); o[0] = seen;", 4),
    "a function of the program": ("::mark(*q); o[0] = seen;", 4),
    "a template": ("mark_any(*q); o[0] = seen;", 4),
    "an explicit template argument": ("mark_any<int>(*q); o[0] = seen;", 4),
    "the pointer of another call": ("mark(*next(p, 1)); o[0] = seen;", 4),
    "after an if": ("if (o[1] == 4) mark(*q); o[0] = seen;", 4),
    "after an else": ("if (o[1] == 3) mark(*p); else mark(*q); o[0] = seen;", 4),
    "in a loop": ("for (int i = 0; i < 2; ++i) mark(*p); o[0] = seen;", 33),
    "in a do loop": ("do mark(*q); while (o[1] < 0); o[0] = seen;", 4),
    "in a case": ("switch (o[1]) { case 4: mark(*q); } o[0] = seen;", 4),
    "a lambda": ("auto store = [=](int x) { o[0] = x; }; store(*q);", 4),
    "a lambda with capitals": (
        "auto storeIt = [=](int x) { o[0] = x; }; storeIt(*q);",
        4,
    ),
}
DECLARATIONS = {
    "a pointer": ("int (*r) = q; o[0] = *r;", 4),
    "a pointer without a value": ("int (*r); r = q; o[0] = *r;", 4),
    "a pointer to a structure": ("S s = {7}; S (*r) = &s; o[0] = r->v;", 7),
    "a pointer to a structure without a value": (
        "S s = {7}; S (*r); r = &s; o[0] = r->v;",
        7,
    ),
    "a pointer to an alias": ("using W = int; W (*r); r = q; o[0] = *r;", 4),
    "a pointer to an array": (
        "int (*r)[2] = nullptr; o[0] = r == nullptr;",
        1,
    ),
    "a reference to an array": (
        "int m[2] = {1, 2}; int (&r)[2] = m; r[1] = 5; o[0] = m[1];",
        5,
    ),
}
PROGRAMS = {**CALLS, **DECLARATIONS}
# What a program declares in front of the kernel, its statements, and what it stores in ``o[0]``. The first name of
# ``name (*r);`` is also one of something else that is not visible there.
HIDDEN = {
    "a template parameter": (
        "template <typename T> __device__ int get(T* q) "
        "{ int val = 3; T* r = &val; { T (*r); r = q; } return (int)*r; }",
        "o[0] = get(q);",
        3,
    ),
    "a template parameter with class": (
        "template <class T> __device__ int get(T* q) "
        "{ int val = 3; T* r = &val; { T (*r); r = q; } return (int)*r; }",
        "o[0] = get(q);",
        3,
    ),
    "a template parameter with the name of a function": (
        "template <typename mark> __device__ int get(int* q) "
        "{ int val = 3; int* r = &val; { mark (*r); r = q; } return *r; }",
        "o[0] = get<int>(q);",
        3,
    ),
    "an alias with the name of a function": (
        "",
        "int* r = p; using mark = int; { mark (*r); r = q; } o[0] = *r;",
        3,
    ),
    "an alias with the name of a function of a namespace": (
        "namespace other { __device__ void store(int a) {} }",
        "int* r = p; using store = int; { store (*r); r = q; } o[0] = *r;",
        3,
    ),
    "a typedef with the name of a function of a namespace": (
        "namespace other { __device__ void store(int a) {} } typedef int store;",
        "int* r = p; { store (*r); r = q; } o[0] = *r;",
        3,
    ),
    "a local structure with the name of a function": (
        "",
        "struct mark { int v; }; mark s = {7}; mark (*r); r = &s; o[0] = r->v;",
        7,
    ),
    "a lambda with the name of a structure of a namespace": (
        "namespace other { struct store { int v; }; }",
        "auto store = [=](int x) { o[0] = x; }; store(*q);",
        4,
    ),
    "a lambda with the name of a structure": (
        "",
        "auto S = [=](int x) { o[0] = x; }; S(*q);",
        4,
    ),
    "a lambda with the name of an alias of a namespace": (
        "namespace other { using store = int; }",
        "auto store = [=](int x) { o[0] = x; }; store(*q);",
        4,
    ),
    "a function behind the block of an alias": (
        "",
        "{ using mark = int; mark (*r); r = q; o[1] = *r; } mark(*p); o[0] = seen;",
        3,
    ),
}


@pytest.mark.parametrize("before, body, expected", HIDDEN.values(), ids=HIDDEN)
def test_the_visible_name_decides(tmp_path, before, body, expected):
    path = tmp_path / "program.cu"
    path.write_text(
        f'{DECLARED}{before}\nextern "C" __global__ void k(int* o) '
        f"{{ int* p = o; int* q = o + 1; {body} }}",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += (
        "\nfloat* o;\nvoid compute_main() { int v[2] = {3, 4}; k(v); o[0] = v[0]; }\n"
    )
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [expected]


@pytest.mark.parametrize("body, expected", PROGRAMS.values(), ids=PROGRAMS)
def test_a_statement_is_a_call_unless_it_starts_with_a_type(tmp_path, body, expected):
    path = tmp_path / "program.cu"
    path.write_text(
        f'{DECLARED}extern "C" __global__ void k(int* o) '
        f"{{ int* p = o; int* q = o + 1; {body} }}",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += (
        "\nfloat* o;\nvoid compute_main() { int v[2] = {3, 4}; k(v); o[0] = v[0]; }\n"
    )
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [expected]


@pytest.mark.parametrize(
    "name",
    [
        *("uintptr_t", "intptr_t", "ptrdiff_t", "clock_t", "size_t", "uint32_t"),
        *("ushort", "ulong", "dim3", "float3", "cuFloatComplex"),
        *("std::array<int, 2>", "cuda::std::array<int, 2>", "cuda::std::span<int>"),
    ],
)
def test_a_type_of_a_header_declares_a_pointer(tmp_path, name):
    path = tmp_path / "program.cu"
    path.write_text(
        '#include <cstdint>\nextern "C" __global__ void k(int* o) '
        f"{{ int* r = o; {{ {name} (*r); r = nullptr; }} o[1] = *r; }}",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert "(*r);" not in code
    # The inner pointer has its own declaration, and the outer one keeps its value.
    assert re.search(r"\{\s*[\w ]+\*+ r;\s*r = nullptr;\s*\}", code), code


def test_a_header_type_without_a_value_hides_the_outer_pointer(tmp_path):
    path = tmp_path / "program.cu"
    path.write_text(
        '#include <cstdint>\nextern "C" __global__ void k(int* o) '
        "{ uintptr_t val = 3; uintptr_t second = 7; uintptr_t* r = &val; "
        "{ uintptr_t (*r); r = &second; } o[0] = (int)*r; }",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += "\nfloat* o;\nvoid compute_main() { int v[1] = {0}; k(v); o[0] = v[0]; }\n"
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [3]


@pytest.mark.parametrize("name", ["ssize_t", "std::string", "sink"])
def test_an_unknown_name_is_refused(tmp_path, name):
    path = tmp_path / "program.cu"
    path.write_text(
        f'extern "C" __global__ void k(int* o) {{ int* r = o; {{ {name} (*r); }} }}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="is not declared"):
        crosstl.translate(str(path), backend="cuda", format_output=False)


def test_a_functor_parameter_is_called(tmp_path):
    path = tmp_path / "program.cu"
    path.write_text(
        f'{DECLARED}extern "C" __global__ void k(int* o) '
        "{ apply([=](int x) { o[1] = x; }, o); }",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += (
        "\nfloat* o;\nvoid compute_main() { int v[2] = {3, 4}; k(v); o[0] = v[1]; }\n"
    )
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [3]
