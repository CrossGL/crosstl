"""The overload that a Metal call means, by the values that each target computes.

Every overload of a program returns a number of its own, and the expected ones follow C++'s rules: the best
conversions first ([over.ics.rank]), then a function that is no template, then the most specialized template
([over.match.best], [temp.func.order]).
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

ANY = "template <typename T> T foo(T x) { return x * 3; }\n"
VECTOR = "template <typename T, int N> vec<T, N> foo(vec<T, N> x) { return x * 4; }\n"
PAIR = "template <typename T> vec<T, 2> foo(vec<T, 2> x) { return x * 6; }\n"
MEMORY = "template <typename T> T foo(device T* x) { return *x * 5; }\n"
CONSTANT_MEMORY = "template <typename T> T foo(const device T* x) { return *x * 7; }\n"
INTEGER = "int foo(int x) { return 9; }\n"

CASES = {
    "vector": (
        ANY + VECTOR,
        "foo(1.0f), foo(float2(1)).x, foo(uint3(1)).x",
        [3, 4, 4],
    ),
    "vector-first": (
        VECTOR + ANY,
        "foo(1.0f), foo(float2(1)).x, foo(uint3(1)).x",
        [3, 4, 4],
    ),
    "three-templates": (
        ANY + VECTOR + PAIR,
        "foo(1.0f), foo(float2(1)).x, foo(uint3(1)).x, foo(foo(int2(1))).y",
        [3, 6, 4, 36],
    ),
    # `foo(T)` takes a `device float*` as it is, and `foo(const device T*)` would add `const`.
    "pointers": (
        ANY + MEMORY + CONSTANT_MEMORY,
        "foo(ones[0]), foo(ones + 1), foo(&two[1])",
        [3, 7, 10],
    ),
    "function": (
        ANY + INTEGER,
        "foo(1.0f), foo(int(i)), foo(2u), foo(short(1))",
        [3, 9, 6, 3],
    ),
    "function-first": (
        INTEGER + ANY + VECTOR + "float2 foo(float2 x) { return 20; }\n",
        "foo(2u), foo(int(i)), foo(float2(1)).x, foo(float3(1)).x, foo(int2(1)).x",
        [6, 9, 20, 4, 4],
    ),
    # A `float` parameter would convert the `half`.
    "half": (
        ANY + "float foo(float x) { return 11; }\n",
        "foo(half(2)), foo(1.0f)",
        [6, 11],
    ),
    "structure": (
        "struct Complex { float a, b; };\n"
        + ANY
        + "float foo(Complex x) { return x.a + x.b; }\n",
        "foo(Complex{2.0f, 5.0f}), foo(1.0f)",
        [7, 3],
    ),
    "only-the-function": (
        ANY + "float foo(float x) { return 11; }\n",
        "foo(1.0f)",
        [11],
    ),
    "structure-template": (
        "template <typename U> struct Pair { uint index; U val; };\n"
        "Pair<float> foo(Pair<float> x, ushort y) { return Pair<float>{y, 9}; }\n"
        "template <typename U> Pair<U> foo(Pair<U> x, ushort y) { return Pair<U>{y, x.val * U(3)}; }\n"
        "template <typename U> U through(U x) { return foo(Pair<U>{1, x}, 1).val; }\n",
        "foo(Pair<float>{1, 2.0f}, 1).val, foo(Pair<int>{1, 2}, 1).val, through(1.0f), through(1)",
        [9, 6, 9, 3],
    ),
    "argument-count": (
        ANY + "float foo(float x, float y) { return 12; }\n",
        "foo(foo(1.0f), 2.0f), foo(foo(1.0f, 1.0f))",
        [12, 36],
    ),
    "from-a-template": (
        ANY
        + VECTOR
        + INTEGER
        + "template <typename U> U twice(U x) { return foo(x) + foo(x); }\n",
        "twice(1.0f), twice(float2(1)).y, twice(1)",
        [6, 8, 18],
    ),
    "two-parameters": (
        "template <typename T, typename U> float pick(T a, U b) { return 1; }\n"
        "template <typename T> float pick(T a, T b) { return 2; }\n"
        "template <typename T> float pick(T a, int b) { return 3; }\n"
        "float pick(float a, uint b) { return 4; }\n",
        "pick(1.0f, half(1)), pick(1.0f, 1.0f), pick(1u, 1), pick(1.0f, 1u), pick(1u, short(1))",
        [1, 2, 3, 4, 1],
    ),
    "matrices": (
        "template <typename T> float dim(T x) { return 1; }\n"
        "template <typename T, int C, int R> float dim(matrix<T, C, R> x) { return C * 10 + R; }\n"
        "template <typename T> float dim(matrix<T, 2, 2> x) { return 5; }\n",
        "dim(1.0f), dim(float3x4(1)), dim(float2x2(1))",
        [1, 34, 5],
    ),
    "arrays": (
        "template <typename T> float len(T x) { return 1; }\n"
        "template <typename T, int N> float len(thread T (&x)[N]) { return N; }\n"
        "float four() { float q[4] = {1, 2, 3, 4}; return len(q) + len(q[2]) * 10; }\n",
        "len(1.0f), four()",
        [1, 14],
    ),
    "namespace": (
        "namespace ns {\n" + ANY + VECTOR + INTEGER + "}\n",
        "ns::foo(1.0f), ns::foo(float2(1)).x, ns::foo(1)",
        [3, 4, 9],
    ),
    "methods": (
        "struct S {\n"
        "    template <typename T> float at(T x) const { return 1; }\n"
        "    template <typename T> float at(vec<T, 2> x) const { return 2; }\n"
        "    float at(int x) const { return 3; }\n"
        "};\n",
        "S().at(1.0f), S().at(float2(1)), S().at(1), S().at(uint2(1)), S().at(1u)",
        [1, 2, 3, 2, 1],
    ),
    # Calls on values that have no name.
    "values": (
        "struct S {\n"
        "    float w;\n"
        "    template <typename T> float at(T x) const { return w + x; }\n"
        "    template <typename T> S grown(T x) const { return S{w + float(x)}; }\n"
        "    float at(int x) const { return w * 100 + x; }\n"
        "};\n"
        "S make(float a) { return S{a}; }\n"
        "S pick(S a, S b, bool c) { return c ? a : b; }\n",
        "make(2).at(1.5f), make(make(3).at(0.5f)).at(1), make(2).grown(3).at(1u), "
        "pick(make(1), S{5}, false).at(0.25f) + S{2.0f}.at(1), make(4).grown(1.0f).grown(1).w",
        [3.5, 351, 6, 206.25, 6],
    ),
    "functors": (
        "struct Op {\n"
        "    template <typename T> T operator()(T x) { return x * 2; }\n"
        "    template <typename T> vec<T, 2> operator()(vec<T, 2> x) { return x * 5; }\n"
        "    float operator()(int x) { return 8; }\n"
        "};\n"
        "template <typename O, typename T> T run(T x) { return O()(x); }\n",
        "run<Op>(1.0f), run<Op>(3), run<Op>(float2(1)).x, Op()(1), Op()(1u)",
        [2, 8, 5, 8, 2],
    ),
}


def _split(calls):
    depth, parts = 0, [""]
    for character in calls:
        depth += (character in "([{") - (character in ")]}")
        if character == "," and not depth:
            parts.append("")
        else:
            parts[-1] += character
    return parts


def kernel_source(functions, calls):
    stores = "\n".join(
        f"    o[{index}] = {call.strip()};" for index, call in enumerate(_split(calls))
    )
    return f"""#include <metal_stdlib>
using namespace metal;
{functions}
kernel void pick_one(device float* o [[buffer(0)]], const device float* ones [[buffer(1)]],
                     device float* two [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
{stores}
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_instance_of_a_kernel_template_calls_the_function(target, tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
float foo(float x) { return 11; }
template <typename T> T foo(T x) { return x * 3; }
template <typename T> T bar(T x) { return foo(x) * 2; }
template <typename T> kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[0] = foo(o[0]) + bar(o[1]);
    o[1] = foo(int(o[1]));
}
template [[host_name("run_float")]] kernel void run<float>(device float*, uint);
"""
    values = kernel_values(tmp_path, source, target, [("f", [1.0, 2.0])], 1)
    assert list(values[0]) == [33, 6]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_call_means_the_overload_that_cpp_chooses(case, target, tmp_path):
    functions, calls, expected = CASES[case]
    values = kernel_values(
        tmp_path,
        kernel_source(functions, calls),
        target,
        [("f", [0.0] * len(expected)), ("f", [1.0, 1.0]), ("f", [2.0, 2.0])],
        1,
    )
    assert list(values[0]) == expected
