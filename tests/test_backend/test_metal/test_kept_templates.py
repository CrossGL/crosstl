"""Metal templates in CrossGL and Metal output.

Both keep a template as a generic function where that says the same. Where it doesn't, they get its instances: the
program is translated on from the CrossGL or Metal output here, and its values are compared.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_backend.test_metal.test_overload_ranking_values import (
    CASES,
    kernel_source,
)

SUFFIXES = {"cgl": ".cgl", "metal": ".metal"}
TRAITS = """
template <typename T> struct IsWide { static constant constexpr bool value = sizeof(T) > 2; };
template <typename T> float width(T x) { return IsWide<T>::value ? 1.0f : 0.0f; }
template <typename T> struct Limits { static constant constexpr float hi = 4.0f; };
template <> struct Limits<half> { static constant constexpr float hi = 2.0f; };
template <typename T> float highest(T x) { return Limits<T>::hi; }
"""
FUNCTORS = """
struct Add { float operator()(float a, float b) { return a + b; } };
struct Mul { template <typename T> T operator()(T a, T b) { return a * b; } };
template <typename Op, typename T> T apply(T a, T b) { return Op()(a, b); }
template <typename Op> struct Reducer { Op op; float run(float a, float b) { return op(a, b); } };
"""
RECURSION = """
template <int N> float power(float x) { return x * power<N - 1>(x); }
template <> float power<0>(float x) { return 1.0f; }
"""
DEFAULTS = """
template <typename F> struct Half;
template <> struct Half<float> { using type = half; };
template <uint N> struct Half<vec<float, N>> { using type = vec<half, N>; };
template <typename F, typename type = typename Half<F>::type> F quant(F x) { type h = type(x); return F(h); }
template <typename F, typename H = typename Half<F>::type> F twice(F x) { H h = H(x); return F(h + h); }
"""
MEMORY = """
template <typename T> void put(device T* p, uint i, T v) { p[i] = v; }
template <typename T> void keep(threadgroup T* p, uint i, T v) { p[i] = v; }
"""
PROGRAMS = {
    "traits": (
        TRAITS,
        "o[0] = width(1.0f); o[1] = width(half(1)); o[2] = highest(1.0f); o[3] = highest(half(1));",
        [1, 0, 4, 2],
    ),
    "functors": (
        FUNCTORS,
        "Reducer<Add> r; o[0] = apply<Add>(1.0f, 2.0f); o[1] = apply<Mul>(3.0f, 4.0f); o[2] = r.run(5.0f, 6.0f);",
        [3, 12, 11],
    ),
    "recursion": (
        RECURSION,
        "o[0] = power<3>(2.0f); o[1] = power<0>(5.0f);",
        [8, 1],
    ),
    "defaults": (
        DEFAULTS,
        "o[0] = quant(2049.0f); o[1] = twice(float2(1.0f, 3.0f)).y; o[2] = twice(1025.0f);",
        [2048, 6, 2050],
    ),
    "memory": (
        MEMORY,
        "threadgroup float t[2]; put(o, 0, 9.0f); keep(t, 1, 7.0f); o[1] = t[1];",
        [9, 7],
    ),
}


def program(functions, body):
    return f"""#include <metal_stdlib>
using namespace metal;
{functions}
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ {body} }}
"""


def translated_twice(tmp_path, source, through, buffers):
    path = tmp_path / "first.metal"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), through, format_output=False)
    suffix = SUFFIXES[through]
    return kernel_values(tmp_path, code, "opengl", buffers, 1, suffix=suffix)[0]


@pytest.mark.parametrize("through", SUFFIXES)
@pytest.mark.parametrize("name", PROGRAMS)
def test_what_a_generic_function_cannot_say_is_instantiated(tmp_path, name, through):
    functions, body, expected = PROGRAMS[name]
    buffers = [("f", [0.0] * len(expected))]
    source = program(functions, body)
    assert list(translated_twice(tmp_path, source, through, buffers)) == expected


@pytest.mark.parametrize("through", SUFFIXES)
@pytest.mark.parametrize("name", sorted(CASES))
def test_overloads_keep_their_meaning(tmp_path, name, through):
    functions, calls, expected = CASES[name]
    source = kernel_source(functions, calls)
    buffers = [("f", [0.0] * len(expected)), ("f", [1.0, 1.0]), ("f", [2.0, 2.0])]
    assert list(translated_twice(tmp_path, source, through, buffers)) == expected


def test_a_plain_template_stays_generic(tmp_path):
    path = tmp_path / "plain.metal"
    functions = "template <typename T> T twice(T x) { return x + x; }"
    path.write_text(program(functions, "o[0] = twice(1.0f);"), encoding="utf-8")
    code = crosstl.translate(str(path), "cgl", format_output=False)
    assert "generic<T> T twice(T x)" in code


def test_a_refused_template_is_named_as_it_is_written(tmp_path):
    path = tmp_path / "missing.metal"
    functions = "template <typename T> T twice(T x) { return missing(x); }"
    path.write_text(program(functions, "o[0] = twice(1.0f);"), encoding="utf-8")
    with pytest.raises(ValueError, match="'missing'"):
        crosstl.translate(str(path), "metal", format_output=False)
