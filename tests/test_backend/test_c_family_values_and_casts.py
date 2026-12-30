"""``(N) - 1`` and ``(T) -1`` in CUDA and HIP: a value in parentheses before an operator, and a cast ([expr.cast]).

The expected values are those of the same C++ program compiled with GCC.
"""

import pytest

import crosstl
from crosstl.backend.CUDA.parenthesized_values import Declarations, _Scope
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SUFFIXES = (".cu", ".hip")
PROGRAM = """
#define NN 9
constexpr int C = 3; enum E { X = 2, Y };
typedef int Idx; using U32 = unsigned; typedef float F;
struct T { static constexpr int M = 4; using Real = short; int Q; };
namespace n { constexpr int W = 8; typedef long long Num; }
template <int S> struct Conf { static constexpr int Size = S * 3; int q; };
__device__ int larger(int A, int B) { return (A) > (B) ? (A) : (B); }
template <typename TT, int NT> __device__ int read(int u, int* p) {
  int V = 7; T t; t.Q = 3; int Arr[2] = {1, 6};
  return EXPRESSION;
}
__global__ void compute_main(float* o) {
  int p[12]; for (int i = 0; i < 12; i++) p[i] = i * i + 1;
  o[0] = read<short, 6>(4, p); o[1] = read<short, 6>(-3, p);
}
"""
CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
# Values by what declares them.
VALUES = {
    "constant": ("C", 3),
    "enumerator": ("X", 2),
    "qualified enumerator": ("E::Y", 3),
    "static member": ("T::M", 4),
    "static member of a template": ("Conf<2>::Size", 6),
    "constant of a namespace": ("n::W", 8),
    "macro": ("NN", 9),
    "local variable": ("V", 7),
    "element": ("Arr[1]", 6),
    "field": ("t.Q", 3),
    "template argument": ("NT", 6),
}
# Expressions with a value ``c`` in parentheses, and their results for ``u``.
EXPRESSIONS = {
    "(N) + u": lambda c, u: c + u,
    "(N) - u": lambda c, u: c - u,
    "(N) * u": lambda c, u: c * u,
    "(N) & u": lambda c, u: c & u,
    "(N) - (u) * 2": lambda c, u: c - u * 2,
    "(N) < u": lambda c, u: c < u,
    "(N) <= u || u == -3": lambda c, u: c <= u or u == -3,
    "(N) == 3 ? 1 : 2": lambda c, u: 1 if c == 3 else 2,
    "u > 0 ? (N) : 1": lambda c, u: c if u > 0 else 1,
    "(int)(N) - u": lambda c, u: c - u,
    "(int)(N) >= u": lambda c, u: c >= u,
    "p[(N)]": lambda c, u: c * c + 1,
    "p[(N) - 1]": lambda c, u: (c - 1) ** 2 + 1,
    "larger((N), (N) + u)": lambda c, u: max(c, c + u),
}
CASTS = {
    "(Idx) -u + 1": [-3, 4],
    "(U32) -u > 3u": [1, 0],
    "(int)((F) -u * 0.5f)": [-2, 1],
    "(TT) *p + (TT) -u": [-3, 4],
    "(TT)(u - 70000)": [-4460, -4467],
    "(T::Real)(u + 70000)": [4468, 4461],
    "(T::Real) -u": [-4, 3],
    "(int)((n::Num) +u << 33 >> 33)": [4, -3],
    "(const Idx) ~u": [-5, 2],
}

KERNEL = """
%s
__global__ void compute_main(float* o) { %s }
"""
KERNEL_CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
# Names that stand for a value in one place and for a type in another ([basic.scope]).
# Its parameter means nothing outside of it.
UNRELATED = "template<class abs> struct S { abs x; };"
SCOPES = {
    "a template parameter with the name of a variable": (
        "template<typename abs> struct S { abs x; };",
        "int a = 2, abs = 5; o[0] = (abs) - a; o[1] = abs;",
        [3, 5],
    ),
    "a variable declared with decltype": (
        "template<typename abs> struct S { abs x; };",
        "int a = 2; decltype(a) abs = 5; o[0] = (abs) - a; o[1] = abs;",
        [3, 5],
    ),
    "a reference to a variable in parentheses": (
        UNRELATED,
        "int a = 2, v = 5; int& abs(v); o[0] = (abs) - a; o[1] = abs;",
        [3, 5],
    ),
    "a decltype variable in braces": (
        UNRELATED,
        "int a = 2; decltype(a) abs{5}; o[0] = (abs) - a; o[1] = abs;",
        [3, 5],
    ),
    "a second declarator that is a reference": (
        UNRELATED,
        "int a = 2, v = 5, &abs(v); o[0] = (abs) - a; o[1] = (abs) * a;",
        [3, 10],
    ),
    "references of a named type and an rvalue": (
        UNRELATED + " struct W { using V = int; };",
        "int a = 2, v = 5; const W::V& abs(v); o[0] = (abs) - a; { int&& abs(7); o[1] = (abs) - a; }",
        [3, 5],
    ),
    "a reference that hides a type": (
        "typedef short T;",
        "int a = 70000, v = 5; { int& T(v); o[0] = (T) - a; } o[1] = (int)((T) - a);",
        [-69995, -4464],
    ),
    "a type in another function": (
        "__device__ int g(int a) { using abs = short; return (int)((abs) - a); }",
        "int a = 2, v = 5; int& abs(v); o[0] = (abs) - a; o[1] = g(70000);",
        [3, -4464],
    ),
    "a conversion after an operator": (
        "typedef short T;",
        "int a = 70000, v = 70001; o[0] = v & T(a); v & T(a); o[1] = (int)((T) - a);",
        [4464, -4464],
    ),
    "a conversion in a condition": (
        "typedef short T;",
        "int a = 70000, v = 7; o[0] = v > 3 ? v : v & T(a); if (v > T(3)) T(a); o[1] = (int)((T) - a);",
        [7, -4464],
    ),
    "members in one declaration": (
        "struct Config { static constexpr int X = 1, Size = 4; };",
        "int a = 3; o[0] = (Config::Size) * a; o[1] = (Config::X) - a;",
        [12, -2],
    ),
    "an operator on the next line": (
        "constexpr int N = 3;",
        "int a = 5; o[0] = (N)\n < a; o[1] = (N)\n - a;",
        [1, -2],
    ),
    "line breaks in the parentheses": (
        "constexpr int N = 3;",
        "int a = 5; o[0] = (N\n) < a; o[1] = (\nN)\n\n* a;",
        [1, 15],
    ),
    "a value parameter and a type parameter": (
        "template <int N> __device__ int f(int a) { return (N) - a; } template <typename N> __device__ int g(int a) { return (int)((N) - a) + 1; }",
        "o[0] = f<7>(2); o[1] = g<int>(2);",
        [5, -1],
    ),
    "a variable that hides a type": (
        "using T = short;",
        "int a = 70000; o[0] = (int)((T) - a); { int T = 9; o[1] = (T) - a; }",
        [-4464, -69991],
    ),
    "a type that hides a constant": (
        "constexpr int T = 4;",
        "int a = 70000; o[0] = (T) - a; { using T = short; o[1] = (int)((T) - a); }",
        [-69996, -4464],
    ),
    "a type after the block of a variable": (
        "using T = short;",
        "int a = 70000; { int T = 9; a += (T) - 9; } o[0] = (int)((T) - a); o[1] = 1;",
        [-4464, 1],
    ),
    "parameters of functions": (
        "typedef short T; __device__ int f(int T, int b) { return (T) - b; } __device__ int g(int b) { return (int)((T) - b); }",
        "o[0] = f(5, 70000); o[1] = g(70000);",
        [-69995, -4464],
    ),
    "the variable of a loop": (
        "typedef short T;",
        "int a = 70000, r = 0; for (int T = 0; T < 3; ++T) { r += (T) - a; } o[0] = r; o[1] = (int)((T) - a);",
        [-209997, -4464],
    ),
    "the second variable of a loop": (
        "typedef short T;",
        "int a = 70000, r = 0; for (int i = 0, T = 2; i < 3; ++i) r += (T) - a; o[0] = r; o[1] = (int)((T) - a);",
        [-209994, -4464],
    ),
    "the variable of a loop over an array": (
        "typedef short T;",
        "int q[2] = {5, 6}; int a = 70000, r = 0; for (int T : q) r += (T) - a; o[0] = r; o[1] = (int)((T) - a);",
        [-139989, -4464],
    ),
    "the parameter of a lambda": (
        "typedef short T;",
        "int a = 70000; auto f = [&](int T) -> int { return (T) - a; }; o[0] = f(4); o[1] = (int)((T) - a);",
        [-69996, -4464],
    ),
    "a member with the name of a type": (
        "typedef short T; struct S { int T = 5; __device__ int f(int a) const { return (T) - a; } }; ",
        "S s; o[0] = s.f(70000); o[1] = (int)((T) - 70000);",
        [-69995, -4464],
    ),
    "a member declared after its use": (
        "typedef short T; struct S { int q = 1; __device__ int f(int a) const { return (V) - a; } int V = 6; }; using V = float;",
        "S s; o[0] = s.f(7); o[1] = (int)((V) - 7);",
        [-1, -7],
    ),
    "a member of the base": (
        "typedef short T; struct B { int V = 6; }; struct S : public B { __device__ int f(int a) const { return (V) - a; } }; using V = short;",
        "S s; o[0] = s.f(70000); o[1] = (int)((V) - 70000);",
        [-69994, -4464],
    ),
    "initializers of a constructor": (
        "typedef short T; struct S { int v; int w; __device__ S(int T) : v{(T) - 70000}, w((T) - 1) {} };",
        "S s(4); o[0] = s.v; o[1] = s.w;",
        [-69996, 3],
    ),
    "enumerators": (
        "enum G { T = 3, U = (T) - 5 };",
        "int a = 70000; o[0] = (T) - a; o[1] = (U) - a;",
        [-69997, -70002],
    ),
    "an enumeration with a scope": (
        "enum class G { T = 3 }; typedef short T;",
        "int a = 70000; o[0] = (int)((T) - a); o[1] = (int)G::T;",
        [-4464, 3],
    ),
    "a type of a structure": (
        "struct C { using V = short; static constexpr int N = 4; }; constexpr int V = 3;",
        "int a = 70000; o[0] = (int)((C::V) - a); o[1] = (V) - a;",
        [-4464, -69997],
    ),
    "a constant of a namespace": (
        "namespace n { constexpr int T = 4; __device__ int f(int a) { return (T) - a; } } typedef short U;",
        "int a = 70000; o[0] = (n::T) - a; o[1] = n::f(a);",
        [-69996, -69996],
    ),
    "two names in one typedef": (
        "typedef short T, *PT;",
        "int a = 70000; short b = 3; PT p = &b; o[0] = (int)((T) - a); o[1] = (*p) - a;",
        [-4464, -69997],
    ),
    "a conversion in the arguments of a call": (
        "typedef short T; __device__ int f(int a, int b) { return a - b; }",
        "int a = 70000, b = 2; o[0] = f(a * b, T(a)); o[1] = (int)((T) - a);",
        [135536, -4464],
    ),
    "a conversion in braces": (
        "typedef short T; struct P { int a, b; };",
        "int a = 70000; int y = 3; P p{a * y, T(a)}; o[0] = p.b; o[1] = (int)((T) - a);",
        [4464, -4464],
    ),
    "a structure with the name of a variable": (
        "struct N { int v; };",
        "int N = 4, a = 3; o[0] = (N) - a; o[1] = (N) * a;",
        [1, 12],
    ),
    "references and pointers": (
        "typedef short T; __device__ int f(const int& T, int* U) { return (T) - (*U) + (U[0]) * 2; }",
        "int a = 70000; o[0] = f(3, &a); o[1] = (int)((T) - a);",
        [70003, -4464],
    ),
    "an element of an array": (
        "typedef short T;",
        "int a = 70000; int T[2] = {3, 4}; o[0] = (T[1]) - a; o[1] = (T)[0];",
        [-69996, 3],
    ),
    "a structure in a structure": (
        "struct A { struct B { static constexpr int N = 4; int q; }; using N = short; int z; };",
        "int a = 70000; o[0] = (A::B::N) - a; o[1] = (int)((A::N) - a);",
        [-69996, -4464],
    ),
    "a namespace in two parts": (
        "namespace n { constexpr int P = 3; } namespace n { constexpr int Q = 4; __device__ int f(int a) { return (P) * a; } }",
        "int a = 7; o[0] = (n::Q) - a; o[1] = n::f(a);",
        [-3, 21],
    ),
    "the branches of a condition": (
        "typedef short T;",
        "int a = 70000; if (a < 1) { int T = 3; o[0] = (T) - a; } else { o[0] = (int)((T) - a); } o[1] = 1;",
        [-4464, 1],
    ),
}


def results(tmp_path, suffix, expression):
    path = tmp_path / f"program{suffix}"
    path.write_text(PROGRAM.replace("EXPRESSION", expression), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    return host.run_on_host(tmp_path, code + CALLER, {"result": [0.0, 0.0]})["result"]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("kind", VALUES)
def test_a_value_in_parentheses_is_not_a_cast(tmp_path, suffix, kind):
    name, value = VALUES[kind]
    # All expressions in one program; the digits of the sum tell them apart.
    parts, expected = [], [0, 0]
    for index, (text, result) in enumerate(EXPRESSIONS.items(), 3):
        parts.append(f"((int)({text.replace('N', name)}) * {index * index})")
        for at, u in enumerate((4, -3)):
            expected[at] += int(result(value, u)) * index * index
    assert results(tmp_path, suffix, " + ".join(parts)) == expected


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("expression", CASTS)
def test_a_type_in_parentheses_is_a_cast(tmp_path, suffix, expression):
    assert results(tmp_path, suffix, expression) == CASTS[expression]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("case", SCOPES)
def test_the_visible_declaration_decides(tmp_path, suffix, case):
    declarations, body, expected = SCOPES[case]
    path = tmp_path / f"program{suffix}"
    path.write_text(KERNEL % (declarations, body), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    found = host.run_on_host(tmp_path, code + KERNEL_CALLER, {"result": [0.0, 0.0]})
    assert found["result"] == expected


@pytest.mark.parametrize(
    "source, answers",
    [
        ("int a ; Foo b = a * c ; ( a ) - ( b ) * ( Foo ) - 1 ;", [True, True, None]),
        ("typedef int ( * Fn ) ( int x ) ; ( Fn ) & p ;", [False]),
        ("typedef struct { int x ; } P ; ( P ) * p ;", [False]),
        ("enum class G : int { A } ; ( G ) - 1 ; ( G :: A ) - 1 ;", [False, True]),
        ("using T = Q ; { int T ; ( T ) - 1 ; } ( T ) - 1 ;", [True, False]),
        ("template < typename T > int f ( ) { ( T ) - 1 ; ( T :: N ) - 1 ; }", [0, 1]),
        ("auto [ a , b ] = p ; ( a ) - 1 ; ( b ) - 1 ;", [True, True]),
        (
            "template < bool B > struct S { int N ; } ; ( S < ( 1 > 2 ) > :: N ) - 1 ;",
            [1],
        ),
        ("( M ) - 1 ; ( std :: size_t ) - 1 ;", [None, None]),
        ("template < class T > struct S { } ; ( T ) - 1 ;", [None]),
        (
            "typedef short T ; int a ; a & T ( b ) ; x = a > T { b } ; ( T ) - 1 ;",
            [False],
        ),
        ("typedef short T ; vector < int > & T ( b ) ; ( T ) - 1 ;", [True]),
        ("struct X { using T = short ; } ; ( T ) - 1 ;", [None]),
        ("struct X { int T ; } ; ( T ) - 1 ;", [None]),
        *(
            (f"typedef short T ; struct X {{ int T ; }} ; {text}", [False])
            for text in (
                "int c = X :: h ( ( T ) - 1 ) ;",
                "int c = 1 + X :: h ( ( T ) - 1 ) ;",
                "int c = 1 , d = X :: h ( ( T ) - 1 ) ;",
                "int c ( X :: h ( ( T ) - 1 ) ) ;",
                "int c { X :: h ( ( T ) - 1 ) } ;",
                "int c [ X :: h ( ( T ) - 1 ) ] ;",
                "static_assert ( X :: h ( ( T ) - 1 ) ) ;",
                "enum E { A = X :: h ( ( T ) - 1 ) } ;",
                "template < int N = X :: h ( ( T ) - 1 ) > int c ;",
                "struct Y { int c = X :: h ( ( T ) - 1 ) ; } ;",
                "int f ( int n = X :: h ( ( T ) - 1 ) ) ;",
                "int f ( ) { return X :: h ( ( T ) - 1 ) ; }",
                "int f ( ) { X :: h ( ( T ) - 1 ) ; }",
            )
        ),
        (
            "typedef short T ; struct X { int T ; } ; int X :: f ( int n = ( T ) - 1 ) ;",
            [True],
        ),
        ("namespace n { int T ; } ( T ) - 1 ;", [None]),
        ("namespace n { int T ; } using namespace n ; ( T ) - 1 ;", [True]),
        ("namespace n { int T ; } using n :: T ; ( T ) - 1 ;", [True]),
        (
            "inline namespace v { namespace n { int T ; } } namespace n { ( T ) - 1 ; }",
            [True],
        ),
        (
            "namespace a { int T ; } namespace b { typedef short T ; namespace c { using namespace a ; ( T ) - 1 ; } }",
            [False],
        ),
        (
            "inline namespace v { typedef short T ; inline namespace w { namespace n { int U ; } } } "
            "namespace n { ( T ) - 1 ; ( U ) - 1 ; } ( T ) - 1 ;",
            [False, True, False],
        ),
        (
            "inline namespace v { inline namespace w { using namespace v ; } using namespace w ; } "
            "namespace n { int T ; ( T ) - 1 ; } ( T ) - 1 ;",
            [True, None],
        ),
        ("namespace { namespace n { int T ; } } namespace n { ( T ) - 1 ; }", [None]),
        (
            "namespace { int T ; namespace n { typedef short T ; ( T ) - 1 ; } ( T ) - 1 ; } ( T ) - 1 ;",
            [False, True, True],
        ),
        (
            "typedef short T ; namespace n { int T ; } namespace n { ( T ) - 1 ; } ( T ) - 1 ;",
            [True, False],
        ),
        (
            "struct P { int T ; } ; struct Q { typedef short T ; } ; struct R { using A = Q ; } ; "
            "using A = P ; ( A :: T ) - 1 ; ( R :: A :: T ) - 1 ;",
            [True, False],
        ),
        ("namespace n { int T ; ( T ) - 1 ; } ( T ) - 1 ;", [True, None]),
        (
            "namespace n { int T ; } { using namespace n ; ( T ) - 1 ; } ( T ) - 1 ;",
            [True, None],
        ),
        (
            "namespace a { int T ; } namespace b { using namespace a ; } namespace a { using namespace b ; } "
            "using namespace b ; ( T ) - 1 ; ( Q ) - 1 ;",
            [True, None],
        ),
        (
            "namespace n { int T ; } namespace m { typedef short T ; } ( T ) - 1 ;",
            [None],
        ),
        ("typedef short T ; [ & T = v ] { ( T ) - 1 ; } ; ( T ) - 1 ;", [True, False]),
        ("typedef short T ; f ( [ T { v } ] { ( T ) - 1 ; } , ( T ) - 1 ) ;", [1, 0]),
        ("typedef short T ; if ( int T = 1 ) ; else ( T ) - 1 ; ( T ) - 1 ;", [1, 0]),
    ],
)
def test_what_a_name_stands_for(source, answers):
    words = source.split()
    declarations = Declarations(words)
    found = [
        declarations.is_value(index)
        for index in range(len(words))
        if declarations.path(index) is not None and words[index] == "("
    ]
    assert found == answers


@pytest.mark.parametrize("used", [False, True])
def test_a_lookup_does_not_visit_every_namespace(monkeypatch, used):
    visits = []
    find = _Scope.find
    monkeypatch.setattr(
        _Scope, "find", lambda *arguments: visits.append(1) or find(*arguments)
    )
    counts = []
    for size in (10, 100):
        namespaces = " ".join(
            f"namespace n{i} {{ int M{i} ; }} {f'using namespace n{i} ;' if used else ''}"
            for i in range(size)
        )
        words = f"{namespaces} ( M3 ) - 1 ; ( Q ) - 1 ;".split()
        # The first one was ``(n3::M3)`` before the parser dropped the qualifier, unless ``n3`` is used.
        first = words.index("(") + 1
        declarations = Declarations(words, {} if used else {first: "n3"})
        visits.clear()
        places = sorted(declarations.scopes)[-2:]
        assert [declarations.is_value(place) for place in places] == [True, None]
        counts.append(len(visits))
    assert counts[0] == counts[1]


# Values that are declared by a condition, a loop or the captures of a lambda, and what the kernel stores.
STATEMENTS = {
    "review else": (
        "int a = 2, v = 5; if (int abs = 5; abs < 1) o[0] = 0; else o[0] = (abs) - a; o[1] = v;",
        [3, 5],
    ),
    "review lambda": (
        "int a = 2, v = 5; auto f = [abs=v,a](){return (abs)-a;}; o[0] = f(); o[1] = v;",
        [3, 5],
    ),
    "then": (
        "int a = 2; if (int abs = 5; abs > 1) o[0] = (abs) - a; else o[0] = 0;",
        [3, 0],
    ),
    "else if": (
        "int a = 2; if (int abs = 5; abs < 1) o[0] = 0; else if (a > 5) o[0] = 1; else o[0] = (abs) - a;",
        [3, 0],
    ),
    "braces then else if": (
        "int a = 2; if (int abs = 5; abs < 1) { o[0] = 0; } else if (a > 5) o[0] = 1; else { o[0] = (abs) - a; }",
        [3, 0],
    ),
    "dangling": (
        "int a = 2; if (int abs = 5; abs > 1) if (a > 5) o[0] = 1; else o[0] = (abs) - a; o[1] = 4;",
        [3, 4],
    ),
    "two elses": (
        "int a = 2; if (int abs = 5; abs < 1) if (a > 5) o[0] = 1; else o[0] = 9; else o[0] = (abs) - a; o[1] = 4;",
        [3, 4],
    ),
    "in for": (
        "int a = 2; if (int abs = 5; abs < 1) for (int i = 0; i < 2; ++i) o[i] = 0; else for (int i = 0; i < 2; ++i) o[i] = (abs) - a;",
        [3, 3],
    ),
    "do in if": (
        "int a = 2; if (int abs = 5; abs < 1) do o[0] = 0; while (0); else o[0] = (abs) - a;",
        [3, 0],
    ),
    "do block": (
        "int a = 2; if (int abs = 5; abs < 1) do { o[0] = 0; } while (0); else o[0] = (abs) - a;",
        [3, 0],
    ),
    "do cond": (
        "int a = 2, abs = 5; do o[0] = (abs) - a; while ((abs) - a > 9); o[1] = (abs) - 1;",
        [3, 4],
    ),
    "while": (
        "int a = 2; if (int abs = 5; abs < 1) while (a < 0) ++a; else o[0] = (abs) - a;",
        [3, 0],
    ),
    "switch": (
        "int a = 2; if (int abs = 5; abs < 1) switch (a) { case 1: o[0] = 1; } else o[0] = (abs) - a;",
        [3, 0],
    ),
    "constexpr": (
        "int a = 2; if constexpr (constexpr int abs = 5; abs < 1) o[0] = 0; else o[0] = (abs) - a;",
        [3, 0],
    ),
    "condition var": (
        "int a = 2; if (int abs = 5) o[0] = (abs) - a; else o[0] = (abs) - 1;",
        [3, 0],
    ),
    "condition var 0": (
        "int a = 2; if (int abs = a - 2) o[0] = 7; else o[0] = (abs) - a;",
        [-2, 0],
    ),
    "ends": (
        "typedef short T; int a = 2; if (int T = 5; T < 1) o[0] = 0; else o[0] = (T) - a; o[1] = (T) - a;",
        [3, -2],
    ),
    "ends block": (
        "typedef short T; int a = 2; if (int T = 5; T < 1) { o[0] = 0; } else { o[0] = (T) - a; } o[1] = (T) - a;",
        [3, -2],
    ),
    "ends for": (
        "typedef short T; int a = 2; for (int T = 5; T < 6; ++T) o[0] = (T) - a; o[1] = (T) - a;",
        [3, -2],
    ),
    "lambda in then": (
        "int a = 2; if (int abs = 5; abs < 1) { auto g = [](int x) { return x; }; o[0] = g(1); } else o[0] = (abs) - a;",
        [3, 0],
    ),
    "capture second": (
        "int a = 2, v = 5; auto f = [a, abs = v](){ return (abs) - a; }; o[0] = f();",
        [3, 0],
    ),
    "capture default": (
        "int a = 2, v = 5; auto f = [=, abs = v](){ return (abs) - a; }; o[0] = f();",
        [3, 0],
    ),
    "capture ends": (
        "typedef short T; int a = 2; auto f = [T = 5, a](int y){ return (T) - a + y; }; o[0] = f(0); o[1] = (T) - a;",
        [3, -2],
    ),
    "capture param": (
        "int a = 2, v = 5; auto f = [abs = v](int b){ return (abs) - b; }; o[0] = f(a);",
        [3, 0],
    ),
    "lambda param": (
        "int a = 2; auto f = [a](int abs){ return (abs) - a; }; o[0] = f(5);",
        [3, 0],
    ),
    "nested lambda": (
        "int a = 2, v = 5; auto f = [abs = v, a](){ auto g = [abs, a](){ return (abs) - a; }; return g() + (abs) - a; }; o[0] = f();",
        [6, 0],
    ),
    "capture call": (
        "int a = 2; auto f = [abs = larger(3, 5), a](){ return (abs) - a; }; o[0] = f();",
        [3, 0],
    ),
    "lambda arrow": (
        "int a = 2, v = 5; auto f = [abs = v, a]() -> int { return (abs) - a; }; o[0] = f();",
        [3, 0],
    ),
    "mutable": (
        "int a = 2, v = 5; auto f = [abs = v, a]() mutable { return (abs) - a; }; o[0] = f();",
        [3, 0],
    ),
    "lambda in if else": (
        "int a = 2, v = 5; if (int abs = 5; abs < 1) o[0] = 0; else o[0] = [abs, a](){ return (abs) - a; }();",
        [3, 0],
    ),
    "lambda then else": (
        "int a = 2; if (int abs = 5; abs < 1) o[0] = [](int x){ return x; }(3); else o[0] = (abs) - a;",
        [3, 0],
    ),
    "array": (
        "int a = 2; int abs[2] = {5, 6}; o[0] = (abs[0]) - a; o[1] = (abs[a - 1]) - a;",
        [3, 4],
    ),
    "local": (
        "int a = 2, abs = 5; { using abs = short; o[1] = (abs) - a; } o[0] = (abs) - a;",
        [3, -2],
    ),
}
STATEMENT_KERNEL = """
struct P { int x, y; };
__device__ int larger(int m, int n) { return m > n ? m : n; }
%s
extern "C" __global__ void compute_main(float* o) { %s }
%s
"""
ALIAS = "struct Other { using abs = short; int x; };"


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("alias_first", [True, False], ids=["before", "after"])
@pytest.mark.parametrize("body, expected", STATEMENTS.values(), ids=STATEMENTS)
def test_an_alias_of_another_scope_makes_no_cast(
    tmp_path, suffix, alias_first, body, expected
):
    path = tmp_path / f"program{suffix}"
    places = (ALIAS, body, "") if alias_first else ("", body, ALIAS)
    path.write_text(STATEMENT_KERNEL % places, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    found = host.run_on_host(tmp_path, code + KERNEL_CALLER, {"result": [0.0, 0.0]})
    assert found["result"] == expected


# Declarations, the body of a kernel and what it stores. The fields and the alias of the other structures do not matter.
DECLARATIONS = {
    "a type of the library": (
        "",
        "int a = 2; o[0] = (int32_t)-a; o[1] = (int32_t)+a;",
        [-2, 2],
    ),
    "a small type of the library": (
        "",
        "int a = 2; o[0] = (uint8_t)-a; o[1] = (int)(size_t)+a;",
        [254, 2],
    ),
    "a cast of a dereference": (
        "",
        "int a = 300; int* p = &a; o[0] = (uint8_t)*p; o[1] = (int32_t)*p;",
        [44, 300],
    ),
    "alias": (
        "using I = short; typedef unsigned char T;",
        "int a = 70000; o[0] = (I)-a; o[1] = (T)+a;",
        [-4464, 112],
    ),
    "local alias": (
        "",
        "using I = short; int a = 70000; o[0] = (I)-a; o[1] = 1;",
        [-4464, 1],
    ),
    "local value": (
        "typedef short T;",
        "int a = 2, T = 5; o[0] = (T)-a; o[1] = (T)+a;",
        [3, 7],
    ),
    "using namespace": (
        "namespace n { constexpr int N = 5; } using namespace n;",
        "int a = 2; o[0] = (N) - a; o[1] = (n::N) - a;",
        [3, 3],
    ),
    "using namespace in block": (
        "typedef short T; namespace n { constexpr int N = 5; }",
        "int a = 2; { using namespace n; o[0] = (N) - a; } o[1] = (T)-a;",
        [3, -2],
    ),
    "using nested": (
        "namespace n { namespace m { constexpr int N = 5; } } using namespace n::m;",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "using then nested": (
        "namespace n { namespace m { constexpr int N = 5; } } using namespace n;",
        "int a = 2; o[0] = (m::N) - a; o[1] = 0;",
        [3, 0],
    ),
    "using name": (
        "namespace n { constexpr int N = 5; } using n::N;",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "using type": (
        "namespace n { typedef short N; } using n::N;",
        "int a = 70000; o[0] = (N)-a; o[1] = 0;",
        [-4464, 0],
    ),
    "using name in block": (
        "namespace n { constexpr int N = 5; }",
        "int a = 2; using n::N; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "unnamed namespace": (
        "namespace { constexpr int N = 5; }",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "unnamed in named": (
        "namespace n { namespace { constexpr int N = 5; } }",
        "int a = 2; o[0] = (n::N) - a; o[1] = 0;",
        [3, 0],
    ),
    "extern C": (
        'extern "C" { constexpr int N = 5; }',
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "extern C type": (
        'extern "C" { typedef short T; }',
        "int a = 70000; o[0] = (T)-a; o[1] = 0;",
        [-4464, 0],
    ),
    "two parts": (
        "namespace n { constexpr int N = 5; } namespace n { __device__ int f(int a) { return (N) - a; } }",
        "o[0] = n::f(2); o[1] = 0;",
        [3, 0],
    ),
    "two parts type": (
        "namespace n { typedef short T; } namespace n { __device__ int f(int a) { return (T)-a; } }",
        "o[0] = n::f(70000); o[1] = 0;",
        [-4464, 0],
    ),
    "a::b": (
        "namespace n { constexpr int N = 5; } namespace n::m { __device__ int f(int a) { return (N) - a; } } constexpr int K = 9;",
        "int a = 2; o[0] = n::m::f(2); o[1] = (K) - a;",
        [3, 7],
    ),
    "method outside": (
        "struct S { static constexpr int N = 5; int q; __device__ int f(int a); }; __device__ int S::f(int a) { return (N) - a; }",
        "S s{1}; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "field outside": (
        "struct S { int N; __device__ int f(int a) const; }; __device__ int S::f(int a) const { return (N) - a; }",
        "S s{5}; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "type outside": (
        "struct S { typedef short T; int q; __device__ int f(int a); }; __device__ int S::f(int a) { return (T)-a; }",
        "S s{1}; o[0] = s.f(70000); o[1] = 0;",
        [-4464, 0],
    ),
    "no params outside": (
        "struct S { int N, a; __device__ int f(); }; __device__ int S::f() { return (N) - a; }",
        "S s{5, 2}; o[0] = s.f(); o[1] = 0;",
        [3, 0],
    ),
    "operator outside": (
        "struct S { int N; __device__ int operator()(int a) const; }; __device__ int S::operator()(int a) const { return (N) - a; }",
        "S s{5}; o[0] = s(2); o[1] = 0;",
        [3, 0],
    ),
    "template outside": (
        "template <typename V> struct S { V N; __device__ V f(V a); }; template <typename V> __device__ V S<V>::f(V a) { return (N) - a; }",
        "S<int> s{5}; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "base outside": (
        "struct B { int N; }; struct S : B { __device__ int f(int a); }; __device__ int S::f(int a) { return (N) - a; }",
        "S s; s.N = 5; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "function in namespace outside": (
        "namespace n { constexpr int N = 5; __device__ int f(int a); } __device__ int n::f(int a) { return (N) - a; }",
        "o[0] = n::f(2); o[1] = 0;",
        [3, 0],
    ),
    "template base": (
        "template <typename V> struct B { V N; }; struct S : B<int> { __device__ int f(int a) { return (N) - a; } };",
        "S s; s.N = 5; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "enumerator in namespace": (
        "namespace n { enum Mode { N = 5 }; } using namespace n;",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
}
CALLED = (
    "struct X { int int32_t, T; static __device__ int f(int x) { return x; } "
    "__device__ int g(int x) const { return x + int32_t; } "
    "static constexpr int h(int x) { return x; } "
    "__device__ int own(int a); }; __device__ int X::own(int a) { return X::f((T) - a); } "
)
DECLARATIONS |= {
    "arguments of a call": (
        CALLED,
        "int a = 2; o[0] = X::f((int32_t)-a); o[1] = X::f((int32_t)+a);",
        [-2, 2],
    ),
    "arguments of nested calls": (
        CALLED,
        "int a = 2; X x{1, 0}; o[0] = X::f(X::f((int32_t)-a) * 3); o[1] = x.g((int32_t)-a);",
        [-6, -1],
    ),
    "a call in a condition and a lambda": (
        CALLED,
        "int a = 2; if (X::f((int32_t)-a) < 0) o[0] = 7; auto f = [a]() { return X::f((int32_t)-a); }; o[1] = f();",
        [7, -2],
    ),
    "a call in a constant": (
        CALLED + "constexpr int c{X::h((int32_t)-2)};",
        "o[0] = c; o[1] = 0;",
        [-2, 0],
    ),
    "a call in the function of the structure": (
        CALLED,
        "X x{1, 5}; o[0] = x.own(2); o[1] = 0;",
        [3, 0],
    ),
}
DECLARATIONS |= {
    "an alias of a namespace": (
        "namespace n { namespace m { constexpr int N = 5; } } namespace q = n::m;",
        "int a = 2; o[0] = (q::N) - a; o[1] = 0;",
        [3, 0],
    ),
    "an alias of a namespace that is used": (
        "namespace n { namespace m { constexpr int N = 5; } } namespace q = n::m; using namespace q;",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "a namespace that uses another one": (
        "namespace n { constexpr int N = 5; } namespace w { using namespace n; __device__ int f(int a) { return (N) - a; } } typedef short G;",
        "int a = 2; o[0] = w::f(a); o[1] = (G)-a;",
        [3, -2],
    ),
    "a namespace that is used through another one": (
        "namespace n { constexpr int N = 5; } namespace w { using namespace n; } using namespace w;",
        "int a = 2; o[0] = (N) - a; o[1] = 0;",
        [3, 0],
    ),
    "a namespace that uses a name": (
        "namespace n { constexpr int N = 5; } namespace w { using n::N; __device__ int f(int a) { return (N) - a; } }",
        "int a = 2; o[0] = w::f(a); o[1] = 0;",
        [3, 0],
    ),
    "a type of a namespace": (
        "namespace n { typedef short T; }",
        "int a = 70000; o[0] = (n::T)-a; o[1] = 0;",
        [-4464, 0],
    ),
    "a structure of a namespace": (
        "namespace n { struct S { static constexpr int N = 5; typedef short T; }; }",
        "int a = 70000; o[0] = (n::S::N) - a; o[1] = (n::S::T)-a;",
        [-69995, -4464],
    ),
    "a base in a namespace": (
        "namespace n { struct B { int N; }; } struct S : n::B { __device__ int f(int a) { return (N) - a; } };",
        "S s; s.N = 5; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "a member function of a namespace outside": (
        "namespace n { constexpr int N = 5; struct S { int q; __device__ int f(int a); }; } __device__ int n::S::f(int a) { return (N) - a; }",
        "n::S s{1}; o[0] = s.f(2); o[1] = 0;",
        [3, 0],
    ),
    "a value that hides a used one": (
        "namespace n { constexpr int W = 5; }",
        "short W = 1; int a = 2; { using namespace n; o[0] = (W) - a; } o[1] = (W) - a;",
        [-1, -1],
    ),
    "a type that hides a used value": (
        "namespace n { constexpr int W = 5; }",
        "using namespace n; int a = 70000; { typedef short W; o[0] = (W)-a; } o[1] = (W) - a;",
        [-4464, -69995],
    ),
    "a type of an unnamed namespace": (
        "namespace { typedef short G; }",
        "int a = 70000; o[0] = (G)-a; o[1] = 0;",
        [-4464, 0],
    ),
}
OTHERS = (
    "namespace detail { extern int int32_t, uint8_t; } struct Other { using N = short; int q; }; "
    "struct More { int T, int32_t, uint8_t, I; };"
)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("others_first", [True, False], ids=["before", "after"])
@pytest.mark.parametrize(
    "declarations, body, expected", DECLARATIONS.values(), ids=DECLARATIONS
)
def test_a_member_of_another_structure_changes_nothing(
    tmp_path, suffix, others_first, declarations, body, expected
):
    path = tmp_path / f"program{suffix}"
    kernel = f"{declarations} {KERNEL % ('', body)}"
    path.write_text(
        "#include <stdint.h>\n"
        + (f"{OTHERS} {kernel}" if others_first else f"{kernel} {OTHERS}"),
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    found = host.run_on_host(tmp_path, code + KERNEL_CALLER, {"result": [0.0, 0.0]})
    assert found["result"] == expected
