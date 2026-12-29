"""Calls of generic functions that share their name, and of those that take a ``vec<T, N>``.

The one whose parameters fit the arguments best is called, and then the most specialized one, as in C++.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

ANY = "generic<T> T foo(T x) { return x * T(3); }\n"
SIZED = """
generic<T, N> vec<T, N> foo(vec<T, N> x) { vec<T, N> y = x; return vec<T, N>(y) * T(4); }
"""
PAIR = "generic<T> vec<T, 2> foo(vec<T, 2> x) { return x * T(6); }\n"
CASES = {
    "sized": (
        SIZED,
        ["foo(vec2(1.0)).x", "float(foo(ivec3(1)).z)", "foo<float, 4>(vec4(1.0)).w"],
        [4, 4, 4],
    ),
    "scalar-or-sized": (
        ANY + SIZED,
        ["foo(1.0)", "foo(vec2(1.0)).x", "float(foo(uvec3(1u)).x)"],
        [3, 4, 4],
    ),
    "sized-first": (
        SIZED + ANY,
        ["foo(1.0)", "foo(vec2(1.0)).x", "float(foo(uvec3(1u)).x)"],
        [3, 4, 4],
    ),
    "pair": (
        PAIR + ANY,
        ["foo(1.0)", "foo(vec2(1.0)).x", "foo(vec3(1.0)).x"],
        [3, 6, 3],
    ),
    "three": (
        ANY + SIZED + PAIR,
        ["foo(1.0)", "foo(vec2(1.0)).x", "foo(vec3(1.0)).x"],
        [3, 6, 4],
    ),
    "same-types": (
        """
generic<T, U> float foo(T a, U b) { return 1.0; }
generic<T> float foo(T a, T b) { return 2.0; }
""",
        ["foo(1.0, 2)", "foo(1.0, 1.0)", "foo(2, 2)"],
        [1, 2, 2],
    ),
    "concrete-parameters": (
        """
generic<T> float foo(T a, vec2 b) { return 1.0; }
generic<T> float foo(T a, vec3 b) { return 2.0; }
generic<T> float foo(T a, int b) { return 3.0; }
generic<T> float foo(T a, float b) { return 4.0; }
""",
        ["foo(1, vec2(1.0))", "foo(1, vec3(1.0))", "foo(1.0, 1)", "foo(2.0, 1.0)"],
        [1, 2, 3, 4],
    ),
    "callers": (
        ANY + SIZED + """
generic<T> T bar(T x) { return foo(x); }
generic<T> T twice(T x) { return bar(x) + bar(foo(x)); }
""",
        ["bar(1.0)", "bar(vec3(1.0)).z", "twice(vec2(1.0)).y", "twice(1.0)"],
        [3, 4, 20, 12],
    ),
    "structures": (
        """
struct Item { float x; }
generic<T> float foo(T a) { return 1.0; }
generic<T> float foo(vec<T, 2> a) { return 2.0; }
float foo(Item a) { return a.x; }
""",
        ["foo(Item(3.0))", "foo(uvec2(1u))", "foo(bvec2(true))", "foo(true)"],
        [3, 2, 2, 1],
    ),
    "narrow": (
        """
generic<T, N> T total(vec<T, N> a) {
    T s = T(0);
    for (int i = 0; i < N; i++) { s += a[i]; }
    return s;
}
""",
        [
            "float(total(u16vec3(65535u, 2u, 1u)))",
            "float(total(i8vec2(int8(127), int8(1))))",
            "total(vec4(1.0))",
        ],
        [2, -128, 4],
    ),
    "two-vectors": (
        """
generic<T, N> vec<T, N> between(vec<T, N> a, vec<T, N> b, T t) { return a + (b - a) * t; }
""",
        [
            "between(vec2(1.0), vec2(3.0), 0.5).x",
            "float(between(ivec3(1), ivec3(3), 2).y)",
        ],
        [2, 5],
    ),
}


def program(functions, calls):
    writes = " ".join(f"o[{index}] = {call};" for index, call in enumerate(calls))
    return f"""shader Overloads {{
{functions}
compute {{
    @numthreads(1, 1, 1)
    void main(RWStructuredBuffer<float> o @buffer(0)) {{ {writes} }}
}}
}}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", CASES)
def test_calls_reach_the_function_that_fits_best(tmp_path, name, target):
    functions, calls, expected = CASES[name]
    buffers = [("f", [0.0] * len(expected))]
    source = program(functions, calls)
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cgl")
    assert values[0] == expected


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_size_of_a_written_vector_is_known(tmp_path, target):
    source = """shader Written {
generic<T, N> void set_last(inout vec<T, N> a, T b) { a[N - 1] = b; }
generic<T, N> float last(vec<T, N> a, float x[N]) { return float(a.x) + x[N - 1]; }
compute {
    @numthreads(1, 1, 1)
    void main(RWStructuredBuffer<float> o @buffer(0)) {
        vec3 a = vec3(1.0);
        ivec2 b = ivec2(1);
        set_last(a, 5.0);
        set_last(b, 7);
        float x[2];
        x[0] = 1.0;
        x[1] = 9.0;
        o[0] = a.z;
        o[1] = a.x;
        o[2] = float(b.y);
        o[3] = last(vec2(1.0), x);
    }
}
}
"""
    buffers = [("f", [0.0] * 4)]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cgl")
    assert values[0] == [5, 1, 7, 10]


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl"])
def test_each_call_names_an_instance_of_its_own_function(tmp_path, target):
    path = tmp_path / "overloads.cgl"
    path.write_text(program(*CASES["three"][:2]), encoding="utf-8")
    output = crosstl.translate(str(path), target, format_output=False)
    called = [line.partition("=")[2] for line in output.splitlines() if "o[" in line]
    names = [line.strip().partition("(")[0] for line in called if "foo" in line]
    assert len(set(names)) == 3
    for name, factor in zip(names, (3, 6, 4)):
        # OpenCL C declares each function first.
        body = re.search(rf" {name}\([^;{{}}]*\{{([^}}]*)\}}", output)[1]
        assert f"({factor}" in body
