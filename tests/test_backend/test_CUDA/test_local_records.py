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
BODIES |= {
    "initial value that names a member": (
        "int x = 11; struct S { int x = 4; int y = x + 1; }; S s{}, t{7}; o[0] = s.y; o[1] = t.y;",
        [5, 8],
    ),
    "field with the name of the structure": (
        "struct V { int a = 4; }; struct Holder { int V; int get() { return V + 1; } }; Holder h{};"
        "h.V = 3; V v{}; o[0] = h.V + v.a; o[1] = h.get();",
        [7, 4],
    ),
    "variables with the name of the structure": (
        "struct V { int a = 4; }; V v{}; { int V = 3; o[1] = V; }"
        "for (int V = 0; V < 2; V++) o[1] += V; V w{}; o[0] = v.a + w.a;",
        [8, 4],
    ),
    "parameter with the name of a constant": (
        "constexpr int C = 5; struct S { int a = 1; int get(int C) { return C + a; } }; S s{}; o[0] = s.get(C);",
        [6, 4],
    ),
    "constant behind the structure": (
        "struct S { int a = 1; int get() { return SIZE + a; } }; constexpr int SIZE = 5; S s{}; o[0] = s.get();",
        [21, 4],
    ),
    "variable declared with the keyword": (
        "struct V { int a = 4; }; struct V v{}, w; o[0] = v.a + w.a;",
        [8, 4],
    ),
    "variable of a deduced type with the name of the structure": (
        "short n = 1; struct V { int a = 4; }; { decltype(n) V = 3; o[1] = V; } V v{}; o[0] = v.a;",
        [4, 3],
    ),
    "structure with the name of a constant in an ended block": (
        "{ struct SIZE { int x = 2; }; SIZE c{}; o[1] = c.x; } struct S { int a = SIZE; }; S s{}; o[0] = s.a;",
        [20, 2],
    ),
    "constant of a block before the structure": (
        "{ constexpr int SIZE = 5; o[1] = SIZE; } struct S { int a = SIZE; }; S s{}; o[0] = s.a;",
        [20, 5],
    ),
}
CALLER = """
float* o;
void compute_main() { int v[2] = {3, 4}; k(v); o[0] = v[0]; o[1] = v[1]; }
"""


SIZE = "constexpr int SIZE = 20;\n"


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
    code = translate(SIZE + in_a_kernel(body), target) + CALLER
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


@pytest.mark.parametrize(
    "members",
    [
        "int value() { return C + a; } int get(int C) { return C; }",
        "int value() { return a * C; }",
        "int value() { int r = C; int C = 3; return r + C; }",
        "int value() { { int C = 3; a += C; } return a + C; }",
        "int value() { for (int C = 0; C < 3; C++) a += C; return a + C; }",
        "int value() { for (int C = 0; C < 3; C++) { a += C; } return a + C; }",
        "int value() { return a ? C : 2; }",
        "int value() { switch (a) { case C: return 1; default: return 3; } }",
        "int value() { return twice<C>(); }",
        "S() : a(C) {} int value() { return a; }",
        "enum class E { B, C }; int value() { return C; }",
        "int b[C]; int value() { return b[0]; }",
        "int b = C; int value() { return b; }",
        "int b{C}; int value() { return b; }",
    ],
)
@pytest.mark.parametrize("constant", ["constexpr int C = 5", "enum { B, C = 5 }"])
def test_a_constant_that_moving_would_replace_is_refused(translate, constant, members):
    source = "constexpr int C = 20;\ntemplate <int N> __device__ int twice() { return N * 2; }\n"
    body = (
        f"{constant}; struct S {{ int a = 1; {members} }}; S s{{}}; o[0] = s.value();"
    )
    with pytest.raises(Exception, match="names something that the function declares"):
        translate(source + in_a_kernel(body))


@pytest.mark.parametrize(
    "later",
    [
        "struct C { int x = 2; }; C c{}; o[1] = c.x;",
        "struct k { int x = 2; }; struct k c{}; o[1] = c.x;",
        "enum { C = 9 }; o[1] = C;",
    ],
)
def test_a_later_type_with_the_name_of_a_constant_changes_nothing(translate, later):
    for name in ("C", "k"):
        body = (
            f"constexpr int {name} = 5; struct S {{ int a = 1; int value() {{ return {name} + a; }} }};"
            f"S s{{}}; o[0] = s.value(); {{ {later} }}"
        )
        with pytest.raises(
            Exception, match="names something that the function declares|anonymous_enum"
        ):
            translate(f"constexpr int {name} = 20;\n" + in_a_kernel(body))


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "body, expected",
    [
        ("int x = int(); o[0] = x;", [0, 1]),
        ("float x = float(); o[0] = (int)x;", [0, 1]),
        ("int x = int{}; o[0] = x;", [0, 1]),
        ("auto x = int(); o[0] = x;", [0, 1]),
        ("int x = 4; x = int(); o[0] = x;", [0, 1]),
        ("float3 x = float3(); o[0] = (int)x.y;", [0, 1]),
        ("struct P { int x; }; P p = P(); o[0] = p.x;", [0, 1]),
        ("struct P { int x; }; P p = P{}; o[0] = p.x;", [0, 1]),
        ("struct P { int x; }; P p{5}; p = P(); o[0] = p.x;", [0, 1]),
        ("struct P { int x; }; struct H { P p; int q; }; H h{}; o[0] = h.p.x;", [0, 1]),
        ("V w = V(); o[0] = w.x;", [1, 1]),
    ],
)
def test_a_value_without_arguments_is_zero_next_to_a_structure_that_moves(
    tmp_path, translate, target, body, expected
):
    body = f"struct V {{ int x = 1; }}; V v{{}}; o[1] = v.x; {body}"
    code = translate(in_a_kernel(body), target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0, 0]})["o"] == expected


BOTH = "constexpr int C = 5; struct C { int x = 2; int get() { return x; } };"


@pytest.mark.parametrize(
    "declared",
    [
        BOTH,
        "struct C { int x = 2; }; constexpr int C = 5;",
        "struct C {}; { int C = 5;",
    ],
)
def test_a_constant_hides_a_structure_of_its_block(translate, declared):
    end = "}" * (declared.count("{") - declared.count("}"))
    body = f"{declared} struct S {{ int a = 1; int value() {{ return C + a; }} }}; S s{{}}; o[0] = s.value(); {end}"
    with pytest.raises(Exception, match="names something that the function declares"):
        translate(in_a_kernel(body))


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "body, expected",
    [
        (BOTH + "struct C c{}; o[0] = c.get(); o[1] = C;", [2, 5]),
        (
            "struct C { int x = 2; int get() { return x; } }; C a{}; int C = 5; struct C b{}; "
            "o[0] = a.get() * b.get(); o[1] = C;",
            [4, 5],
        ),
        (
            "struct C { int x = 2; int get() { return x; } } C{}; o[0] = C.get(); o[1] = C.x;",
            [2, 2],
        ),
        (
            BOTH
            + "struct S { struct C c; int value() { return c.get() + 1; } }; S s{}; "
            "o[0] = s.value(); o[1] = C;",
            [3, 5],
        ),
        (
            "constexpr int C = 5; struct C { int x = 2; C next() { C r{}; r.x = x + 1; return r; } }; "
            "struct C c{}; o[0] = c.next().x; o[1] = C;",
            [3, 5],
        ),
        (
            "constexpr int C = 5; { struct C { int x = 2; int get() { return x; } }; C c{}; o[0] = c.get(); } "
            "o[1] = C;",
            [2, 5],
        ),
        (
            BOTH + "o[0] = sizeof(struct C) / sizeof(C); o[1] = C * 2;",
            [1, 10],
        ),
    ],
)
def test_a_variable_and_a_structure_share_a_name(
    tmp_path, translate, target, body, expected
):
    code = translate(in_a_kernel(body), target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize(
    "members",
    [
        "int value(int C = 3) { return C + a; }",
        "int value() { { int C = 3; a += C; } return a; }",
        "int value() { for (int C = 0, i = 1; C < 3; C++) { a += C * i; } return a; }",
        "int value() { return C + a; } int C = 3;",
        "int b = 1, C = 3; int value() { return C + a; }",
        "int value() { int b = 1 < 3, C = 3; return C + b; }",
        "int value() { int* C = &a; return *C + 3; }",
        "S(int C) : a(C + 1) {} S() : S(3) {} int value() { return a; }",
    ],
)
def test_a_structure_that_declares_the_name_itself_moves(translate, members):
    if members.startswith("S("):
        body = f"constexpr int C = 5; struct S {{ int a; {members.replace(' S() : S(3) {}', '')} }}; S s(3);"
    else:
        body = f"constexpr int C = 5; struct S {{ int a = 1; {members} }}; S s{{}};"
    code = translate(in_a_kernel(f"{body} o[0] = s.value();"))
    assert re.search(r"struct k_S\b", code)


DEFAULTS = "struct S { int x = 4; int y = x + 1; };\n"
INITIAL = {
    "empty braces": (DEFAULTS, "int x = 11; S s{}; o[0] = s.y;", [5, 4]),
    "a given member": (DEFAULTS, "int x = 11; S s{7}; o[0] = s.y;", [8, 4]),
    "designated": (
        DEFAULTS,
        "int x = 11; S s{.y = 2}; o[0] = s.x; o[1] = s.y;",
        [4, 2],
    ),
    "temporary": (DEFAULTS, "int x = 11; o[0] = S{}.y; o[1] = S{x}.y;", [5, 12]),
    "array": (
        DEFAULTS,
        "int x = 11; S s[2] = {{1}, {}}; o[0] = s[0].y; o[1] = s[1].y;",
        [2, 5],
    ),
    "loop": (
        DEFAULTS,
        "o[0] = 0; for (int x = 0; x < 3; x++) { S s{x}; o[0] += s.y; }",
        [6, 4],
    ),
    "assignment": (
        DEFAULTS,
        "int x = 11; S s{1, 2}; s = {}; o[0] = s.y; s = S{8}; o[1] = s.y;",
        [5, 9],
    ),
    "without a local variable": (DEFAULTS, "S s{}; o[0] = s.y;", [5, 4]),
    "this": (
        "struct S { int x = 4; int y = this->x + 1; };\n",
        "S s{}; o[0] = s.y;",
        [5, 4],
    ),
    "member function": (
        "struct S { int x = 4; int y = more() + 1; __device__ int more() { return x; } };\n",
        "S s{}; o[0] = s.y;",
        [5, 4],
    ),
    "constant": (
        SIZE + "struct S { int y = SIZE + 1; };\n",
        "int SIZE = 11; S s{}; o[0] = s.y; o[1] = SIZE;",
        [21, 11],
    ),
    "nested": (
        DEFAULTS + "struct T { S s{}; int z = 1; };\n",
        "int x = 11; T t{}; o[0] = t.s.y + t.z;",
        [6, 4],
    ),
    "members without a value": (
        "struct Q { int a; int b; }; struct S { int x; int p[2]; Q q; int y = x + 1; };\n",
        "int x = 11; S s{1}; o[0] = s.p[1] + s.q.b; o[1] = s.y;",
        [0, 2],
    ),
}


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "structure, body, expected", INITIAL.values(), ids=list(INITIAL)
)
def test_an_initial_value_reads_the_members_of_its_structure(
    tmp_path, translate, target, structure, body, expected
):
    code = translate(structure + in_a_kernel(body), target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize(
    "body, message",
    [
        ("int x = 2; T t{x++, x++}; o[0] = t.z;", "depend on their order"),
        ("U u{{5, 6}}; o[0] = u.z;", "values for the array 'p'"),
    ],
)
def test_values_that_no_function_can_take_are_refused(translate, body, message):
    structures = (
        "struct T { int x = 4; int y = 5; int z = x + y; };\n"
        "struct U { int p[2]; int z = p[1]; };\n"
    )
    with pytest.raises(Exception, match=message) as refused:
        translate(structures + in_a_kernel(body))
    assert getattr(refused.value, "code", None)


@pytest.mark.parametrize(
    "members",
    ["int a;", "int a; int b[(2)];", "alignas(16) int a;", "P<int, ((2))> b; int a;"],
)
def test_a_structure_with_plain_members_stays_as_it_was(translate, members):
    body = f"struct V {{ {members} }}; V v; v.a = 1; o[0] = v.a;"
    before = "template <typename T, int N> struct P { T n[N]; };\n"
    code = translate(before + in_a_kernel(body))
    assert re.search(r"\bstruct V\b", code)
