"""``(name) - x`` is a subtraction where the name is a value and a conversion of ``-x`` where it is a type."""

import pytest

from crosstl.translator.declared_values import names_a_value
from tests.kernel_value_helpers import kernel_values

KERNELS = {
    ".slang": (
        "[[vk::binding(0)]] RWStructuredBuffer<uint> o; [[vk::binding(1)]] RWStructuredBuffer<uint> n;"
        '%s\n[shader("compute")] [numthreads(1, 1, 1)] void main() {'
    ),
    ".hlsl": (
        "RWStructuredBuffer<uint> o : register(u0); RWStructuredBuffer<uint> n : register(u1);"
        "%s\n[numthreads(1, 1, 1)] void main() {"
    ),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;"
        "%s\nkernel void k(device uint* o [[buffer(0)]], device uint* n [[buffer(1)]]) {"
    ),
    ".hip": "%s\n__global__ void k(uint* o, uint* n) {",
}
MEMBERS = """
struct S { static const int N = 4; uint m; uint less() { return (m) - 1u; } uint more() { return (this.m) + 1u; } };
"""
GENERIC = "uint f<let N : int>(uint x) { return (N) - 1 + (x) + 1u; }"
WHERE = "T g<T>(T x) where T : __BuiltinArithmeticType { return (T)-1 + (x) + x; }"
SLANG = [
    ("", "(a) - b", -4),
    ("", "(a)++ + (a)", 11),
    ("", "((a)) + (1u)", 6),
    ("struct Q { int v; }; int neg(Q q) { return (q.v) - 3; }", "neg({5})", 2),
    (MEMBERS, "(S.N) - 1", 3),
    (MEMBERS, "(S(3).m) - (S(4).more()) + S(2).less()", -1),
    ("enum E { A, B = 7 };", "(E.B) + 1", 8),
    ("enum { P = 3, R };", "(R) - 1", 3),
    ("[UnscopedEnum] enum H { P2 = 3, R2 };", "(R2) - (P2)", 1),
    ("static const int K = 5, L = 9;", "(L) - K", 4),
    (GENERIC, "f<4>(3u)", 7),
    ("func h(x : uint) -> uint { let c = x; return (c) + 1u; }", "h(3u)", 4),
    # Types
    ("typedef uint U;", "(U)-1", -1),
    ("typealias W = int;", "(W)+b", 9),
    (WHERE, "g<uint>(3u)", 5),
]
HLSL = [
    ("enum E { A, B = 7 };", "(E::B) - 1", 6),
    ("enum class F : uint { A, B = 7 };", "(uint)(F::B) - 1u", 6),
    ("struct S { static const int N = 4; };", "(S::N) - 1", 3),
    ("namespace m { static const int N = 4; }", "(m::N) + 1", 5),
    ("typedef uint U;", "(U)-1", -1),
]
HIP = [
    ("__device__ uint r(uint x) { uint* p = &x; return (*p) + 1u; }", "r(4u)", 5),
    ("__device__ uint r(uint x) { const uint* p = &x; return *p; }", "r(4u)", 4),
    (
        "struct cell { uint v; }; __device__ uint r(uint x) { cell c; cell* p = &c; p->v = x; return c.v; }",
        "r(4u)",
        4,
    ),
    ("enum class E : uint { A = 3 };", "(uint)E::A * a", 15),
    ("typedef unsigned uint; typedef unsigned long ulong;", "uint(ulong(4))", 4),
]


@pytest.mark.parametrize(
    ("suffix", "declarations", "expression", "expected"),
    [(".slang", *case) for case in SLANG]
    + [(suffix, *case) for suffix in (".hlsl", ".metal") for case in HLSL]
    + [(".hip", *case) for case in HIP],
)
def test_values_and_types_in_parentheses(
    tmp_path, suffix, declarations, expression, expected
):
    if suffix == ".metal":
        declarations = declarations.replace("static const int", "constant int")
        declarations = declarations.replace("{ constant", "{ static constant")
    body = f"uint a = n[0]; uint b = n[1]; o[0] = uint({expression}); }}\n"
    options = {}
    if suffix in {".metal", ".hip"}:
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    buffers = [("I", [0]), ("I", [5, 9])]
    source = KERNELS[suffix] % f"\n{declarations}" + body
    values = kernel_values(tmp_path, source, "vulkan", buffers, 1, suffix, **options)
    assert values[0] == [expected & 0xFFFFFFFF]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("typedef float3 V ; ( V", False),
        ("enum E { A , B } ; ( E . B", True),
        ("enum E { A , B } ; ( E :: B", True),
        ("enum E { A , B } ; ( E : : B", True),
        ("enum E { A , B } ; ( B", False),
        ("enum : uint { A , B = f ( 1 , 2 ) , C } ; ( C", True),
        ("struct O { struct I { } ; } ; ( O . I", False),
        ("T g < T > ( T x ) where T : I { ( T", False),
        ("float a [ 2 ] = { x , y } ; ( y", False),
    ],
)
def test_enumerators_and_types_are_told_apart(text, expected):
    tokens = [("", word) for word in text.split()]
    assert names_a_value(tokens, len(tokens) - 1) is expected


@pytest.mark.parametrize("prefix", ("uint n ; ( n", "uint n ; ( data . x"))
def test_local_or_swizzle_does_not_read_later_functions(prefix):
    class Token(tuple):
        reads = 0

        def __getitem__(self, key):
            Token.reads += 1
            return super().__getitem__(key)

    words = prefix.split()
    tokens = [("", word) for word in words + [")", "-", "1", ";"]]
    tokens.extend(Token(("", word)) for word in "void other ( ) { }".split())
    assert names_a_value(tokens, len(words) - 1)
    assert not Token.reads


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("void f ( ) { if ( a < b , field ) { if ( ( v . field", False),
        ("enum { Flag } ; void f ( ) { if ( a < b , Flag ) { if ( ( Flag", True),
        ("void f ( ) { Pair < int , float > a , b ; if ( ( b", True),
    ],
)
def test_less_than_before_a_comma_does_not_require_a_closing_angle(prefix, expected):
    words = prefix.split()
    tokens = [("", word) for word in words + ") - m ) { } } }".split()]
    assert names_a_value(tokens, len(words) - 1) is expected
