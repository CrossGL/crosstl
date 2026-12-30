"""Metal's ``array<T, N>``: the braces around its elements, returned arrays and conditionals between two arrays."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

HEADER = """
#include <metal_stdlib>
using namespace metal;
struct Item { float2 a; int k; };
struct List { array<float, 3> v; int k; };
constant array<int2, 2> pairs = {{int2(1, 2), int2(3, 4)}};
constant array<int, 3> numbers = {{1, 2, 3}};
constant array<array<int, 2>, 2> rows = {{{{1, 2}}, {{3, 4}}}};
array<int, 3> steps(int k) { return array<int, 3>{{k, k + 1, k + 2}}; }
array<int, 3> more(int k) { return {{k, k + 1, k + 2}}; }
array<int2, 2> moved(array<int2, 2> a, int k) { a[0] += k; a[1].y -= k; return a; }
array<int2, 2> counted(thread int& n, int2 v) { n += 1; array<int2, 2> r = {v, v * n}; return r; }
float sum(array<float, 3> v) { return v[0] + v[2] + 4; }
float total(List q) { return q.v[0] + q.v[2] + q.k; }
int ends(const int2 p[2], int k) { return p[k].x + p[1].y; }
List made(float f) { List s; s.v = {{f, f + 1, f + 2}}; s.k = 1; return s; }
"""
LISTS = """
kernel void run(device int* i [[buffer(0)]], device float* o [[buffer(1)]]) {
    int one = i[0];
    array<int, 3> a = array<int, 3>{{one, 2, 3}}, b = {{one, 5, 6}}, c = {7, one, 9};
    array<array<int, 2>, 2> n = {{{{1, one}}, {{3, 4}}}}, m = {array<int, 2>{5, one}, array<int, 2>{{7, 8}}};
    array<float2, 2> v = {{{1.0, 2.0}, {3.0, 4.0}}};
    array<Item, 2> s = {{{float2(1, 2), 3}, {float2(4, 5), 6}}}, t = {{{{1, 2}, 3}, {{4, 5}, 6}}};
    array<int, 2> r[2] = {{{1, 2}}, {{3, 4}}};
    array<float, 3> z = {}, y = {{}};
    List l = {{{1.0, 2.0, 3.0}}, 4}, k = {{}, 3};
    o[0] = a[1] * 100 + b[1] * 10 + c[2];
    o[1] = n[1][0] * 100 + n[0][1] * 10 + m[0][0] + m[1][1];
    o[2] = v[1].y + v[0].x * 10;
    o[3] = s[1].a.y * 100 + s[0].k * 10 + t[1].k;
    o[4] = r[1][0] * 10 + r[0][1] + z[one] + y[one];
    o[5] = l.v[1] * 10 + l.k + k.v[one] + k.k;
    o[6] = pairs[one].x * 100 + numbers[2] * 10 + rows[1][0];
    a = {{4, one, 6}};
    o[7] = a[2] * 10;
    a = {};
    o[7] += a[2];
}
"""
CALLS = """
kernel void run(device int* i [[buffer(0)]], device float* o [[buffer(1)]]) {
    int one = i[0];
    array<int2, 2> c = {{int2(1, 2), int2(3, one)}};
    o[0] = steps(one)[2] * 10 + more(one)[one];
    o[1] = sum(array<float, 3>{}) + sum({}) * 10 + sum({{1, 2, 3}}) * 100;
    o[2] = moved(moved(c, 1), 5)[one].x * 10 + moved(c, 2)[0][1];
    o[3] = made(2.0).v[one] * 10 + made(3.0).k;
    o[4] = ends(moved(moved(c, 1), 2).data(), one);
    o[5] = total({{{1.0, 2.0, 3.0}}, 4});
}
"""
CHOICES = """
kernel void run(device int* i [[buffer(0)]], device float* o [[buffer(1)]]) {
    int one = i[0];
    array<int2, 2> c = {int2(1, 2), int2(3, one)};
    array<int2, 2> d = one > 0 ? moved(c, 1) : c;
    o[0] = d[1].y + d[0].x * 10;
    o[1] = (one > 1 ? c : moved(d, one))[1].y;
    o[2] = (one > 0 ? c : d)[0].y;
}
"""
EFFECTS = """
kernel void run(device int* i [[buffer(0)]], device float* o [[buffer(1)]]) {
    int one = i[0], n = 1;
    array<int2, 2> c = {int2(1, 2), int2(3, one)}, d = c;
    d = one > 1 ? counted(n, c[0]) : c;
    o[0] = d[1].x * 10 + n;
    d = one > 0 ? counted(n, c[0]) : c;
    o[1] = d[1].x * 10 + n;
}
"""
PROGRAMS = {
    "lists": (LISTS, [259, 323, 14, 536, 32, 27, 333, 60]),
    "calls": (CALLS, [32, 844, 34, 31, 1, 8]),
    "choices": (CHOICES, [20, -1, 2]),
    "effects": (EFFECTS, [31, 22]),
}


def _values(tmp_path, source, target, count):
    buffers = [("i", [1]), ("f", [0.0] * count)]
    options = {"threadgroup_size": [1, 1, 1]}
    return kernel_values(tmp_path, source, target, buffers, 1, source_options=options)[
        1
    ]


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl", "slang"])
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_values_of_arrays(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    assert _values(tmp_path, HEADER + source, target, len(expected)) == expected


def _translated(tmp_path, source, target):
    path = tmp_path / "arrays.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), target, format_output=False)


def test_values_of_arrays_through_metal(tmp_path):
    source, expected = PROGRAMS["lists"]
    code = _translated(tmp_path, source, "metal")
    assert _values(tmp_path, code, "vulkan", len(expected)) == expected


def test_metal_chooses_between_a_result_and_an_array(tmp_path):
    code = _translated(tmp_path, CHOICES, "metal")
    # A result is an ``array<T, N>`` and ``c`` a C array, which only convert to pointers to their elements.
    assert re.search(r"\(one > 1 \? c : (\w+)\.data\(\)\)\[1\]\.y", code)


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "rust", "mojo", "cgl"])
def test_other_languages_take_the_lists(tmp_path, target):
    code = _translated(tmp_path, LISTS, target)
    assert "{{{{" not in code
