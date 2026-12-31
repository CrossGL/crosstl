"""Unscoped enumerations that a structure of a HIP or CUDA program declares."""

import re

import pytest

import crosstl
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.namespace_qualifiers import strip_namespace_qualifiers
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

# Where names are looked up ([basic.lookup]), and the type of an operand that is not evaluated ([expr.cond]p7).
CASES |= {
    "a name of the program beside a member": (
        "constexpr int M = 6; struct S { int a = 1; enum { M = 3, C = ::M + 1 }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [7, 7],
    ),
    "a function that reads a name of the program": (
        "constexpr int M = 6; constexpr int readM(int x) { return M + x; } struct S { int a = 1; enum { M = 3, C = readM(1) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [7, 7],
    ),
    "a function named by the program scope": (
        "constexpr int M = 6; constexpr int readM(int x) { return ::M + x; } struct S { int a = 1; enum { M = 3, C = ::readM(1) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [7, 7],
    ),
    "an enumerator of the program beside a member": (
        "enum G { M = 6 }; struct S { int a = 1; enum { M = 3, C = ::M + G::M + ::G::M }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [18, 18],
    ),
    "casts of a name of the program": (
        "constexpr int M = 6; struct S { int a = 1; enum { M = 3, C = (short)::M + int(::M) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [12, 12],
    ),
    "an unsigned operand that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : 1u / 0) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "an unsigned first operand that is not taken": (
        "struct S { int a = 1; enum { C = (false ? 1u / 0 : 0) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a signed operand that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : 1 / 0) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [0, 0],
    ),
    "a constant in an operand that is not taken": (
        "constexpr unsigned U = 3; struct S { int a = 1; enum { C = (true ? 0 : U / 0) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a shift that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : 1u << 40) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a choice that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : false ? 1u / 0 : 3) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a negation that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : !(1u / 0)) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [0, 0],
    ),
    "a cast that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : (unsigned)(1 / 0)) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a size that is not taken": (
        "struct S { int a = 1; enum { C = (true ? 0 : sizeof(int) / 0) - 2 > 0, D = 1 }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a call that is not taken": (
        "constexpr unsigned d(int x) { return 1u / x; } struct S { int a = 1; enum { C = (true ? 0 : d(0)) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "a recursive function": (
        "constexpr unsigned d(int x) { return x == 0 ? 1 : 2 * d(x - 1); } struct S { int a = 1; enum { C = d(3) - 9 > 0, D = 4 }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 4],
    ),
    "an earlier enumerator that is not taken": (
        "struct S { int a = 1; enum { B = 1u, C = (true ? 0 : B) - 2, D = C > 0 }; __device__ int f() { return C > 0; } };",
        "S s{}; o[0] = s.f(); o[1] = S::D;",
        [1, 1],
    ),
    "variables in blocks of a function": (
        "constexpr int M = 6; constexpr int g(int x) { int N = M; if (x > 0) { int M = 2; return M + N; } return M; } struct S { int a = 1; enum { M = 3, C = g(1) * 10 + g(0) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [86, 86],
    ),
    "a variable that ends with its block": (
        "constexpr int M = 6; constexpr int g(int x) { if (x > 0) { int M = 2; if (M > 5) { return 1; } } return M; } struct S { int a = 1; enum { M = 3, C = g(1) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [6, 6],
    ),
    "a parameter named like a constant": (
        "constexpr int M = 6; constexpr int g(int M) { return M + ::M; } struct S { int a = 1; enum { M = 3, C = g(1) }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [7, 7],
    ),
    "a function of another structure": (
        "constexpr int g() { return 5; } struct O { int b; static constexpr int g() { return 9; } }; struct S { int a = 1; enum { M = 3, C = O::g() }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [9, 9],
    ),
    "a constant of the base and of the program": (
        "constexpr int M = 6; struct B { int b = 1; enum { M = 8 }; }; struct S : B { int a = 1; enum { C = M * 10 + ::M }; __device__ int f() { return C; } };",
        "S s{}; o[0] = s.f(); o[1] = S::C;",
        [86, 86],
    ),
    "a template parameter named like a constant": (
        "constexpr int M = 6; constexpr int g(int x) { return M + x; } template <int M> struct S { int a = 1; enum { C = ::M + M, D = g(M) }; __device__ int f() { return C; } };",
        "S<4> s{}; o[0] = s.f(); o[1] = S<4>::D;",
        [10, 10],
    ),
}
RANGE = "return (A > 28) * 100 + (int)(C >> 28);"


def declared(enum, result, before="", static=""):
    """A case of a structure with ``enum`` whose member function returns ``result``."""
    method = f"__device__ int f() {{ return {result} }}"
    return f"{before} struct S {{ int a = 1; {static} enum {enum}; {method} }};", CALL


BOTH = "(A > 28) * 100 + (int)(C >> 28);"
# Enumerations by the values and the types of their initial values, and what the member function returns in GCC.
CASES |= {
    name: (*case, [expected, 0])
    for name, case, expected in (
        (
            "negative and above INT_MAX",
            declared("{ A = -1, C = 0xF0000000 }", BOTH),
            15,
        ),
        ("above UINT_MAX", declared("{ C = 0x100000000ULL }", "(int)(C >> 28);"), 16),
        ("below INT_MIN", declared("{ C = -4000000000 }", "(int)(C >> 28);"), -15),
        ("long", declared("{ C = 1L << 33 }", "(int)(C >> 30);"), 8),
        ("unsigned long", declared("{ C = ~0UL >> 24 }", "(int)(C >> 37);"), 7),
        ("INT_MIN", declared("{ C = 1 << 31, D }", "(C - D) * 10 + (C < 0);"), -9),
        ("implicit above INT_MAX", declared("{ A = -1, B = 0x7FFFFFFF, C }", BOTH), 8),
        (
            "implicit above UINT_MAX",
            declared("{ B = 0xFFFFFFFF, C }", "(int)(C >> 28);"),
            16,
        ),
        ("size", declared("E { C = 0x100000000ULL }", "(int)sizeof(E);"), 8),
        ("unsigned shift", declared("{ C = ~0u >> 28 }", "C;"), 15),
        ("unsigned wrap", declared("{ C = 0u - 1, D = C / 2 }", "(int)(D >> 28);"), 7),
        ("negated hexadecimal", declared("{ C = -0x80000000 }", "(int)(C >> 28);"), 8),
        ("comparison", declared("{ C = -1 < 0u, D = -1 < 0 }", "C * 10 + D;"), 1),
        (
            "casts",
            declared(
                "{ C = (unsigned)-1 >> 28, D = (unsigned char)300 }", "C * 100 + D;"
            ),
            1544,
        ),
        ("conditional", declared("{ C = true ? -1 : 0u }", "(int)(C >> 28);"), 15),
        (
            "part that is not evaluated",
            declared("{ C = 0 ? 1 / 0 : 5, D = 1 || 1 / 0 }", "C * 10 + D;"),
            51,
        ),
        (
            "character and size",
            declared("{ C = 'a', D, F = sizeof(int) - 5 > 0 }", "(C + D) * 10 + F;"),
            1951,
        ),
        (
            "fixed type",
            declared(": unsigned { A = 1, C = A - 2 }", "(int)(C >> 28);"),
            15,
        ),
        (
            "fixed 64-bit type",
            declared(": long long { A = -1, C = 1LL << 32 }", BOTH),
            16,
        ),
        (
            "constants of the program",
            declared(
                "{ A = K, C = M }",
                BOTH,
                "constexpr unsigned M = 0xF0000000; constexpr short K = -3;",
            ),
            15,
        ),
        (
            "constant of the structure",
            declared(
                "{ A = -1, C = M }",
                BOTH,
                static="static constexpr unsigned M = 0xF0000000;",
            ),
            15,
        ),
        (
            "constant of another structure",
            declared(
                "{ A = -1, C = T::M }",
                BOTH,
                "struct T { int q; enum { M = 0xF0000000 }; };",
            ),
            15,
        ),
        (
            "another enumeration",
            declared(
                "{ A = -1, C = M }", BOTH, static="enum { L = -1, M = 0xF0000000 };"
            ),
            15,
        ),
        (
            "scoped enumeration",
            declared(
                "{ A = -1, C = (unsigned)G::X }",
                BOTH,
                "enum class G : unsigned { X = ~0u >> 1 };",
            ),
            7,
        ),
        (
            "constexpr function",
            declared(
                "{ A = -1, C = f(2) }",
                BOTH,
                "constexpr unsigned f(int x) { return x > 1 ? 0xF0000000 : 0; }",
            ),
            15,
        ),
    )
}
CASES |= {
    "outside of the structure": (
        "struct S { int a; enum { A = -1, C = 0xF0000000 }; };",
        "o[0] = S::A > 28; o[1] = (int)(S::C >> 28);",
        [0, 15],
    ),
    "field with a wide type": (
        "struct S { enum E { A = -1, C = 0xF0000000 }; E e; __device__ int f() { return e > 28; } };",
        "S s; s.e = S::A; o[0] = s.f(); s.e = S::C; o[1] = s.f();",
        [0, 1],
    ),
    "template argument": (
        "template <unsigned N> struct S { int a = 1; enum { A = -1, C = N }; __device__ int f() { "
        + RANGE
        + " } };",
        "S<0xF0000000> s{}; o[0] = s.f(); S<0x20000000> t{}; o[1] = t.f();",
        [15, 2],
    ),
    "unread one without a known value": (
        "template <typename T> constexpr int size() { return sizeof(T); } "
        "struct S { int a = 1; enum { B = size<int>() }; __device__ int f() { return a; } };",
        CALL,
        [1, 0],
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
    "fields of a base with scoped and unscoped types": (
        "struct S { enum Kind { Zero = 2, One = Zero + 1, Two } kind; "
        "enum class Mode : int { First = 5, Second } mode; int b; }; struct T : S { int c; };",
        "T t; t.kind = T::Two; t.mode = T::Mode::Second; o[0] = int(t.kind); o[1] = int(t.mode);",
        [4, 6],
    ),
    "scoped one with unsigned values": (
        "struct S { int a; enum class E : unsigned { C = ~0u >> 28 }; };",
        "o[0] = int(S::E::C);",
        [15, 0],
    ),
}
# A structure with a member ``M``, and constants ``M`` and functions of the program that its members read.
SPACE = (
    "namespace oo { constexpr int M = 7; namespace in { constexpr int K = 9; } "
    "constexpr int two(int i) { return i * 2; } } "
)
READ = (
    "constexpr int M = 6; constexpr int read(int i, int j = M) { return i + j; } "
    "constexpr int nested(int i, int j = read(1)) { return i * j; } "
    "constexpr int through(int M) { return read(M); } "
)
BOTH = "S s{}; o[0] = s.f(); o[1] = S::C;"


def reader(members, result="C"):
    return "struct S {{ int a = 1; {} __device__ int f() {{ return {}; }} }};".format(
        members,
        result,
    )


CASES |= {
    name: (before, BOTH, expected)
    for name, before, expected in (
        ("a qualified name", SPACE + reader("enum { M = 3, C = oo::M };"), [7, 7]),
        (
            "a name from the outermost scope",
            SPACE + reader("enum { M = 3, C = ::oo::M * 10 + M };"),
            [73, 73],
        ),
        (
            "a name of a nested namespace",
            SPACE + reader("enum { K = 3, C = oo::in::K };"),
            [9, 9],
        ),
        (
            "a name of a namespace alias",
            SPACE + "namespace q = oo; " + reader("enum { M = 3, C = q::M };"),
            [7, 7],
        ),
        (
            "a qualified function",
            SPACE + reader("enum { two = 3, C = oo::two(two) };"),
            [6, 6],
        ),
        (
            "a qualified name before the member",
            SPACE + reader("enum { C = oo::M }; enum { M = 3 };"),
            [7, 7],
        ),
        (
            "a qualified name and a static member",
            SPACE + reader("static constexpr int M = 3; enum { C = oo::M };"),
            [7, 7],
        ),
        (
            "a qualified name and an inherited member",
            SPACE
            + "struct B { enum { M = 3 }; }; struct T : B { enum { C = oo::M }; int a; }; "
            + reader("enum { C = T::C };"),
            [7, 7],
        ),
        (
            "a qualified name in a member function",
            SPACE + reader("enum { M = 3, C = 1 };", "oo::M * 10 + M"),
            [73, 1],
        ),
        (
            "a qualified name in a function defined outside",
            SPACE
            + "struct S { int a = 1; enum { M = 3, C = oo::M }; __device__ int f(); }; "
            "__device__ int S::f() { return oo::M * 10 + M; }",
            [73, 7],
        ),
        (
            "a qualified name and members of other structures",
            SPACE
            + "struct Z { enum { M = 3 }; }; "
            + reader("enum class E { M = 4 }; enum { C = oo::M };", "oo::M"),
            [7, 7],
        ),
        ("a default argument", READ + reader("enum { M = 3, C = read(M) };"), [9, 9]),
        (
            "an argument in place of the default",
            READ + reader("enum { M = 3, C = read(M, M) };"),
            [6, 6],
        ),
        (
            "a default argument that calls a function",
            READ + reader("enum { M = 3, C = nested(M) };"),
            [21, 21],
        ),
        (
            "a default argument in a called function",
            READ + reader("enum { M = 3, C = through(M) };"),
            [9, 9],
        ),
        (
            "a default argument in a member function",
            READ + reader("enum { M = 3, C = 1 };", "read(M)"),
            [9, 1],
        ),
    )
}
# Enumerations that cannot be read, and what the message says about them.
REFUSED = {
    "value": (
        "template <typename T> constexpr int size() { return sizeof(T); } "
        "struct S { int a = 1; enum { B, C = size<int>() }; __device__ int f() { return B; } };",
        CALL,
        "The value of the enumerator 'S::C' cannot be told",
    ),
    "type": (
        "template <unsigned N> struct S { enum E { A = -1, C = N }; E e; __device__ int f() { return e > 28; } };",
        "S<0xF0000000> s; s.e = s.A; o[0] = s.f();",
        "has the type 'long long' only for some template arguments",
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


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("before, body, message", REFUSED.values(), ids=REFUSED)
def test_an_enumeration_that_cannot_be_read_is_refused(
    tmp_path, extension, before, body, message
):
    path = tmp_path / f"program.{extension}"
    path.write_text(KERNEL % (before, body), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        crosstl.translate(str(path), backend="cuda")


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_a_qualified_name_does_not_read_the_field_that_hides_it(tmp_path, extension):
    path = tmp_path / f"program.{extension}"
    before = SPACE + reader("int M = 3; enum { C = 1 };", "oo::M")
    path.write_text(KERNEL % (before, BOTH), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert run_on_host(tmp_path, code + CALLER, {"o": [0, 0]})["o"] == [7, 1]


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "slang", "wgsl"])
def test_other_targets_read_the_constant(tmp_path, target):
    path = tmp_path / "program.hip"
    path.write_text(KERNEL % ("constexpr int C = 20;" + METHOD, CALL), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"\b6 \+ ", code)


FLOATS = """
float* o;
void compute_main() { static int a[3]; static float r[9]; for (int i = 0; i < 3; ++i) a[i] = i + 1;
  k(a, r); for (int i = 0; i < 9; ++i) o[i] = r[i]; }
"""
CALC = """
namespace calc {
__device__ float fminf(float x, float y) { return x * 2.0f + y; }
template <typename T> __device__ T fmaxf(T x, T y) { return x * 3 + y; }
constexpr int M = 7;
struct Inner { __device__ int M(int z) { return z + 1; } };
}
struct Base { float fminf = 9; };
struct Other { __device__ int M(int z) { return z + 1; } };
template <typename T> struct Third { template <int N, bool B> __device__ T M(T z) { return z + N; } };
"""
STORES = """
S s{}; for (int i = 0; i < 3; ++i) {
  o[i] = s.apply(float(a[i])); o[i + 3] = ::fminf(float(a[i]), 2.0f); o[i + 6] = calc::fminf(float(a[i]), 7.0f); }
"""
LIKE_LIBRARY = "__device__ float fminf(float x, float y) { return 100; }"
OWN = "calc::fminf(i, 5.0f)"
# The members of a structure, what its function returns for 1, 2 and 3.
QUALIFIED = {
    "enumerator": ("int a = 1; enum { fminf = 9 };", OWN, [7, 9, 11]),
    "field": ("float fminf = 9;", OWN, [7, 9, 11]),
    "constant": ("static constexpr int fminf = 9;", OWN, [7, 9, 11]),
    "function": (LIKE_LIBRARY, OWN, [7, 9, 11]),
    "leading scope": ("enum { fminf = 9 };", f"::{OWN}", [7, 9, 11]),
    "nested calls": ("float fminf = 9;", f"calc::fminf({OWN}, 1.0f)", [15, 19, 23]),
    "with the field": ("float fminf = 9;", f"{OWN} + fminf", [16, 18, 20]),
    "library": ("float fminf = 9;", "::fminf(i, 2.0f)", [1, 2, 2]),
    "all three": (
        LIKE_LIBRARY,
        f"{OWN} + ::fminf(i, 2.0f) + fminf(i, 1.0f)",
        [108, 111, 113],
    ),
    "template": ("int a; enum { fmaxf = 9 };", "calc::fmaxf(i, 5.0f)", [8, 11, 14]),
    "template with arguments": (
        "__device__ float fmaxf(float x, float y) { return 100; }",
        "calc::fmaxf<float>(i, 5.0f)",
        [8, 11, 14],
    ),
    "comparison": (
        "int a; enum { M = 2 };",
        "(calc::M < i + 5 && 9 > (i)) + 10 * M",
        [20, 20, 21],
    ),
    "comparison with a function of the structure": (
        "int a; __device__ int M(int z) { return z + 1; }",
        "(calc::M < i + 5 && 9 > (i)) + 10 * M(1)",
        [20, 20, 21],
    ),
}


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("place", ["struct S", "struct S : Base", "outside"])
@pytest.mark.parametrize("members, result, expected", QUALIFIED.values(), ids=QUALIFIED)
def test_a_call_into_a_namespace_is_no_call_of_the_library_or_a_member(
    tmp_path, target, extension, place, members, result, expected
):
    if place == "struct S : Base" and "fminf = 9" in members:
        members = "int own = 1;"
    head, body = "__device__ float apply(float i)", f"{{ return {result}; }}"
    if place == "outside":
        record = f"struct S {{ {members} {head}; }}; {head.replace('apply', 'S::apply')} {body}"
    else:
        record = f"{place} {{ {members} {head} {body} }};"
    path = tmp_path / f"program.{extension}"
    path.write_text(
        f'{CALC}{record} extern "C" __global__ void k(const int* a, float* o) {{ {STORES} }}',
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    found = run_on_host(tmp_path, code + FLOATS, {"o": [0] * 9})["o"]
    assert found == [*expected, 1, 2, 2, 9, 11, 13]


class CountedText(str):
    """The text of a token that counts how often it is compared."""

    compared = 0
    __hash__ = str.__hash__

    def __eq__(self, other):
        CountedText.compared += 1
        return str.__eq__(self, other)


def comparisons(source):
    tokens = CudaLexer(source).tokenize()
    CountedText.compared = 0
    strip_namespace_qualifiers(
        tokens,
        kind=lambda token: token[0],
        value=lambda token: CountedText(token[1]),
        renamed=lambda token, text: (token[0], text, *token[2:]),
    )
    return CountedText.compared


# Programs with ``n`` references to names of namespaces that members of the structure around them hide.
LARGE_PROGRAMS = {
    "one name": lambda n: (
        "namespace calc { constexpr int M = 7; } struct S { enum { M = 2 }; int f(int x) { "
        + "x += calc::M; " * n
        + "return x; } };"
    ),
    "a name of an inner namespace": lambda n: (
        "namespace calc { inline namespace v { constexpr int M = 7; } } "
        "struct S { int M; int f(int x) { " + "x += calc::M; " * n + "return x; } };"
    ),
    "comparisons in one statement": lambda n: (
        "namespace calc { constexpr int M = 7; } struct S { int M; bool f(int x) { return "
        + "calc::M < x || " * n
        + "false; } };"
    ),
    "calls of a template": lambda n: (
        "namespace calc { template <class T> T M(T a) { return a; } } struct S { int M; int f(int x) { "
        + "x += calc::M<int>(x); " * n
        + "return x; } };"
    ),
    "many names in one enumeration": lambda n: (
        "namespace calc { enum K { "
        + ", ".join(f"E{i}" for i in range(n))
        + " }; } struct S { "
        + " ".join(f"int E{i};" for i in range(n))
        + " int f(int x) { "
        + " ".join(f"x += calc::E{i};" for i in range(n))
        + " return x; } };"
    ),
    "many namespaces": lambda n: (
        " ".join(f"namespace c{i} {{ constexpr int M = {i}; }}" for i in range(n))
        + " struct S { int M; int f(int x) { "
        + " ".join(f"x += c{i}::M;" for i in range(n))
        + " return x; } };"
    ),
}


@pytest.mark.parametrize("program", LARGE_PROGRAMS.values(), ids=LARGE_PROGRAMS)
def test_the_work_grows_with_the_program_and_not_with_its_square(program):
    assert comparisons(program(400)) < 2.5 * comparisons(program(200))
