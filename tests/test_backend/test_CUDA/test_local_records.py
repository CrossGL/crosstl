"""Member functions and initial values of a structure that a CUDA or HIP function declares."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

# Each body and the first two values it leaves in a buffer that starts with 3 and 4.
BODIES = {
    "initial value, braces": (
        "struct V { int a = 4; int b; }; V v{}; o[0] = v.a + v.b;",
        [4, 4],
    ),
    "initial value": (
        "struct V { int a = 4; int b{2}; }; V v; V w[2]; o[0] = v.a + w[1].b;",
        [6, 4],
    ),
    "member function": (
        "struct V { int a; int twice() const { return a * 2; } }; V v{3}; o[0] = v.twice();",
        [6, 4],
    ),
    "constructor": (
        "struct V { int a; V(int x) : a(x + 1) {} void inc() { a++; } }; V v(3); v.inc(); o[0] = v.a;",
        [5, 4],
    ),
    "variable behind the structure": (
        "struct V { int a = 1; } v, w; v.a++; o[0] = v.a; o[1] = w.a;",
        [2, 1],
    ),
    "base": (
        "struct B { int n = 5; int twice() { return n * 2; } }; struct D : B { int m = 1; };"
        "D d; o[0] = d.twice() + d.m;",
        [11, 4],
    ),
    "member of another local structure": (
        "struct W { int k; }; struct V { W w; int a = 3; int sum() { return w.k + a; } };"
        "V v; v.w.k = 4; o[0] = v.sum();",
        [7, 4],
    ),
    "one name in two blocks": (
        "{ struct V { int a = 1; }; V v; o[0] = v.a; } { struct V { int a = 2; }; V v; o[1] = v.a; }",
        [1, 2],
    ),
    "one name in a block and around it": (
        "struct V { int a = 1; }; { struct V { int a = 2; }; V w; o[1] = w.a; } V v; o[0] = v.a;",
        [1, 2],
    ),
    "operators": (
        "struct V { int a; V operator+(const V& r) const { return V{a + r.a}; } int operator()(int x) const"
        " { return a + x; } }; V v{3}, w{4}; o[0] = (v + w).a; o[1] = v(5);",
        [7, 8],
    ),
    "static member function": (
        "struct V { int a; static int two() { return 2; } }; o[0] = V::two();",
        [2, 4],
    ),
    "member with the name of a constant": (
        "const int a = 9; struct V { int a; int get() { return a; } }; V v{2}; o[0] = v.get() + a;",
        [11, 4],
    ),
}
CALLER = """
float* o;
void compute_main() { int v[2] = {3, 4}; k(v); o[0] = v[0]; o[1] = v[1]; }
"""


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(source, target="cgl"):
        path = tmp_path / f"program.{request.param}"
        path.write_text(source, encoding="utf-8")
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


def in_a_kernel(body):
    return f'extern "C" __global__ void k(int* o) {{ {body} }}\n'


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("body, expected", BODIES.values(), ids=list(BODIES))
def test_a_local_structure_does_what_its_source_does(
    tmp_path, translate, target, body, expected
):
    code = translate(in_a_kernel(body), target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "slang", "wgsl"])
def test_it_means_the_same_as_a_structure_of_the_program(translate, target):
    structure = "struct NAME { int a = 4; int more(int x) const { return a + x; } };"
    use = " NAME v; o[0] = v.more(1);"
    local = translate(in_a_kernel((structure + use).replace("NAME", "V")), target)
    outside = translate(
        structure.replace("NAME", "k_V")
        + "\n"
        + in_a_kernel(use.replace("NAME", "k_V")),
        target,
    )
    assert local == outside


def test_a_function_of_a_namespace_and_a_template_keep_their_structures(translate):
    code = translate("""
namespace n {
__device__ int f(int x) { struct V { int a = 4; }; V v; return v.a + x; }
}
template <typename T> __device__ T g(T x) { struct V { int a = 5; }; V v; return v.a + x; }
""" + in_a_kernel("o[0] = n::f(1) + g(2);"))
    assert re.search(r"struct f_V\b", code)
    assert re.search(r"struct g_V\b", code)


def test_an_operator_keeps_its_structures_and_those_after_it(translate):
    code = translate(
        """
struct P { int n; };
__device__ P operator*(const P& a, int b) { struct V { int a = 4; }; V v; return P{a.n * b + v.a}; }
namespace n { template <int I> struct F { static constexpr int value = I * F<I - 1>::value; };
template <> struct F<0> { static constexpr int value = 1; }; }
""" + in_a_kernel("P p{2}; o[0] = (p * 3).n + n::F<3>::value;"),
        "metal",
    )
    assert "struct operator_V" in code


@pytest.mark.parametrize(
    "body",
    [
        "const int n = 3; struct V { int a = n; }; V v; o[0] = v.a;",
        "enum E { A, B }; struct V { int a = B; }; V v; o[0] = v.a;",
        "using T = int; struct V { T a = 1; }; V v; o[0] = v.a;",
    ],
)
def test_a_structure_that_needs_a_name_of_the_function_is_refused(translate, body):
    with pytest.raises(Exception, match="names something that the function declares"):
        translate(in_a_kernel(body))


def test_a_structure_with_plain_members_stays_as_it_was(translate):
    code = translate(in_a_kernel("struct V { int a; }; V v; v.a = 1; o[0] = v.a;"))
    assert re.search(r"\bstruct V\b", code)
