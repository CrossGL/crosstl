"""Overloads chosen by an empty structure that a condition picks: ``tag(v, typename Chosen<(N > 4)>::type())``."""

import pytest

import crosstl
from tests.metal_case_helpers import CASE_TARGETS, case_kernel, check_cases

DECLARATIONS = """
struct Yes {}; struct No {};
float tag(float v, Yes) { return v + 2.0f; }
float tag(float v, No) { return v - 1.0f; }
template <bool B> struct Chosen { typedef Yes type; };
template <> struct Chosen<false> { typedef No type; };
template <typename T, int N> struct Nested { typedef typename Chosen<(N > 2)>::type type; };
template <typename T> struct Wide { typedef int2 type; };
template <> struct Wide<uint> { typedef uint2 type; };
template <int N> float local(float v) { typename Chosen<(N > 4)>::type t; return tag(v, t); }
template <int N> float direct(float v) { return tag(v, typename Chosen<(N > 4)>::type()); }
template <int N> float braced(float v) { return tag(v, typename Chosen<N == 4>::type{}); }
template <int N> float named(float v) { using W = typename Chosen<(N > 4)>::type; return tag(v, W()); }
template <int N> float nested(float v) { return tag(v, typename Nested<float, N>::type()); }
template <typename T> int sum(T v) { typename Wide<T>::type t = typename Wide<T>::type(v, 2); return int(t.x + t.y); }
"""
CASES = {
    "a local": ("o[0] = local<3>(2); o[1] = local<5>(2);", [1, 4]),
    "an argument": ("o[0] = direct<3>(2); o[1] = direct<5>(2);", [1, 4]),
    "a braced argument": ("o[0] = braced<3>(2); o[1] = braced<4>(2);", [1, 4]),
    "an alias": ("o[0] = named<4>(2); o[1] = named<5>(2);", [1, 4]),
    "a member of a member": ("o[0] = nested<2>(2); o[1] = nested<3>(2);", [1, 4]),
    "a condition without a template": (
        "o[0] = tag(1.0f, typename Chosen<(2 > 3)>::type()); typename Chosen<(3 > 2)>::type yes; o[1] = tag(5.0f, yes);",
        [0, 7],
    ),
    "empty braces of a plain structure": (
        "o[0] = tag(1.0f, Yes{}) * tag(3.0f, No{});",
        [6],
    ),
    "vectors": ("o[0] = sum(3u); o[1] = sum(-4);", [5, -2]),
}


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_the_chosen_type_picks_the_overload(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)


def test_opencl_takes_unnamed_parameters(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(case_kernel(DECLARATIONS, CASES))
    assert "sum_int((-4))" in crosstl.translate(str(path), backend="opencl")
