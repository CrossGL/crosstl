"""Overloaded functions with default values or pointers, where the types of a call's arguments choose the function.

``g(1.5f)`` beside ``g(int x)`` and ``g(float x, int n = 2)`` called the first function in every target, and
``size(s)`` beside ``size(T t)`` and ``size(S s, int n = 2)`` kept its single argument, which no compiler accepts.
A function that ends with a call of another function of its name was a loop without an end in GLSL.
"""

from __future__ import annotations

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

FUNCTIONS = """
struct T { float v; };
struct S { float w; float z; };
@float size(T t) { return t.v; }
@float size(S s, int n = 2) { return s.w * float(n) + s.z; }
@float g(int x) { return float(x) + 100.0f; }
@float g(float x, int n = 2) { return x * float(n); }
@float h(float x, float y = 3.0f) { return x - y; }
@float h(float x, int n, int m = 4) { return x * float(n + m); }
@void add(@inout float x, float y = 1.0f, float z = 2.0f) { x += y * z; }
@void add(@inout float x, int n) { x -= float(n); }
"""
BODY = """
  T t; t.v = 1.0f;
  S s; s.w = 2.0f; s.z = 0.5f;
  int i = 3;
  float r = 1.5f;
  o[0] = size(t) + size(s);
  o[1] = size(s, 5) + g(r);
  o[2] = g(i) + h(r) + h(r, 0.5f);
  o[3] = h(r, i) + h(r, i, i);
  add(r); add(r, 0.5f); add(r, i);
  o[4] = r;
}
"""
EXPECTED = [5.5, 13.5, 102.5, 19.5, 1.5]


def _source(entry, function="", reference="inout float"):
    functions = FUNCTIONS.replace("@inout float", reference).replace("@", function)
    return functions + entry + BODY


SOURCES = {
    ".cu": (
        _source("__global__ void k(float* o) {", "__device__ ", "float&").replace(
            "__device__ __device__", "__device__"
        )
    ),
    ".metal": (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        + _source("kernel void k(device float* o [[buffer(0)]]) {", "", "thread float&")
    ),
    ".hlsl": _source(
        "RWStructuredBuffer<float> o : register(u0);\n[numthreads(1, 1, 1)] void k() {"
    ),
    ".slang": _source(
        "RWStructuredBuffer<float> o;\n"
        '[shader("compute")] [numthreads(1, 1, 1)] void k() {'
    ),
}
SOURCES[".hip"] = SOURCES[".cu"]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_the_types_of_the_written_arguments_choose(tmp_path, suffix, target):
    options = {}
    if suffix in (".cu", ".hip"):
        options["source_options"] = {"threadgroup_size": [1, 1, 1]}
    buffers = [("f", [0.0] * 5)]
    (found,) = kernel_values(
        tmp_path, SOURCES[suffix], target, buffers, 1, suffix=suffix, **options
    )
    assert found == EXPECTED


POINTERS = """
struct T { float v; };
struct U { int a; float b; };
__device__ float size(const T& t) { return t.v; }
__device__ float size(U* t) { t->b += 1.0f; return t->b; }
__device__ float size(T* t) { t->v += 2.0f; return t->v; }
__device__ float sum(const float* p, int n) { float s = 0; for (int i = 0; i < n; i++) s += p[i]; return s; }
__device__ int sum(const int* p, int n) { int s = 0; for (int i = 0; i < n; i++) s += p[i] * 2; return s; }
__device__ float sum(float a, int n) { return a * n; }
__global__ void k(float* o, const int* q) {
  T s; s.v = o[0];
  U u; u.a = 1; u.b = 4.0f;
  float l[3] = {1.0f, 2.0f, 3.5f};
  o[0] = size(s) + size(&s);
  o[1] = size(&u);
  o[2] = sum(o + 3, 2) + sum(l, 3);
  o[3] = sum(q, 2);
  o[4] = sum(2.5f, 3);
  o[5] = sum(&q[1], 1);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_pointers_and_values_choose_between_functions(tmp_path, suffix, target):
    buffers = [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ("i", [1, 2, 3])]
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    found = kernel_values(
        tmp_path, POINTERS, target, buffers, 1, suffix=suffix, **options
    )
    assert found[0] == [4.0, 5.0, 15.5, 6.0, 7.5, 4.0]


def test_a_call_that_only_one_function_takes_gets_the_values(tmp_path):
    source = """
float f(float x, int n = 2) { return x * float(n); }
float f(float x, float y, float z) { return x + y + z; }
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void k() { o[0] = f(o[1]) + f(1.0, 2.0, 3.0); }
"""
    path = tmp_path / "kernel.hlsl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "f(o[1], 2)" in code
    assert "float f(float x)" not in code
