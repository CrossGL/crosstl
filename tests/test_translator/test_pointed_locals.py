"""Pointers to local variables: as reference arguments, and beside another variable with the pointed one's name."""

import pytest

from tests.kernel_value_helpers import kernel_values
from tests.metal_case_helpers import CASE_TARGETS, check_cases

DECLARATIONS = """
struct S { int v; };
struct T { S s; };
void both(thread S& a, const thread S& b) { a.v += b.v; a.v += b.v; }
void number(thread int& a, const thread int& b) { a += b; a += b; }
void more(thread int& a) { a += 2; }
void more(thread S& a) { a.v += 3; }
void parts(thread int* q) { thread int* p = q + 1; number(*p, q[1]); number(*q, *p); }
"""
CASES = {
    "the pointer and its variable": (
        "S a; a.v = 1; thread S* p = &a; both(*p, a); o[0] = a.v;",
        [4],
    ),
    "the variable and its pointer": (
        "S a; a.v = 1; thread S* p = &a; both(a, *p); o[0] = a.v;",
        [4],
    ),
    "an element and a pointer to it": (
        "S a[2]; a[1].v = 1; a[0].v = 0; thread S* p = a + 1; both(*p, a[1]); o[0] = a[1].v;",
        [4],
    ),
    "a member through a pointer": (
        "T t; t.s.v = 1; thread T* p = &t; both(p->s, t.s); o[0] = t.s.v;",
        [4],
    ),
    "a pointer to const": (
        "int a = 3; const thread int* p = &a; number(a, *p); int b = 1; number(b, *p); o[0] = a; o[1] = b;",
        [12, 25],
    ),
    "one reference": (
        "int a = 1; thread int* p = &a; more(*p); o[0] = a;"
        " S s; s.v = 1; thread S* q = &s; more(*q); o[1] = s.v; more(q->v); o[2] = s.v;",
        [3, 4, 6],
    ),
    "elements after the pointer": (
        "int a[4] = {1, 2, 3, 4}; thread int* p = a + 1; int i = 2; more(p[i]); more(*(p + 1)); more(p[0]);"
        " o[0] = a[1]; o[1] = a[2]; o[2] = a[3];",
        [4, 5, 6],
    ),
    "a pointer parameter": (
        "int a[2] = {1, 2}; parts(a); parts(&a[0]); o[0] = a[0]; o[1] = a[1];",
        [81, 32],
    ),
    "a call beside a hiding variable": (
        "int a = 1; thread int* p = &a; { int a = 7; more(*p); o[1] = a; } o[0] = a;",
        [3, 7],
    ),
    "a store beside a hiding variable": (
        "int a = 1; thread int* p = &a; { int a = 7; *p = 5; o[1] = a; } o[0] = a;",
        [5, 7],
    ),
    "a hiding variable of another type": (
        "int a = 1; { thread int* p = &a; float a = 2.5; *p += int(a); o[1] = a; } o[0] = a;",
        [3, 2.5],
    ),
    "a hidden array": (
        "float v[2] = {1, 2}; thread float* q = v;"
        " for (int i = 0; i < 1; i++) { float v = 9; q[1] = v; q[0] += 1; o[2] = v; } o[0] = v[0]; o[1] = v[1];",
        [2, 9, 9],
    ),
}
BYTES = """#include <metal_stdlib>
using namespace metal;
struct Small { uint words[2]; };
struct Large { uint words[4]; };
inline uint read_byte(const thread uint8_t* values, int index) { return values[index]; }
kernel void run(device uint* o [[buffer(0)]]) {
    thread Small local;
    local.words[1] = 0x07000000u + o[2];
    o[0] = read_byte((const thread uint8_t*)&local, 7);
    {
        thread Large local;
        local.words[1] = 0x33000000u;
        local.words[3] = 0x0f000000u + o[2];
        o[1] = read_byte((const thread uint8_t*)&local, 15);
    }
    o[2] = read_byte((const thread uint8_t*)&local, 7);
}
"""
CUDA = """
extern "C" __global__ void run(int* o) {
    int a = 1;
    int* p = &a;
    { int a = 7; *p += 5; o[1] = a; }
    o[0] = a;
}
"""
OPENCL = """
kernel void run(global int* o) {
    int a = 1;
    int* p = &a;
    { int a = 7; *p += 5; o[1] = a; }
    o[0] = a;
}
"""


@pytest.mark.parametrize("target", [*CASE_TARGETS, "slang"])
def test_pointers_to_locals(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)


@pytest.mark.parametrize("target", [*CASE_TARGETS, "slang"])
def test_the_bytes_of_two_structures_of_one_name(tmp_path, target):
    """Every output refused this kernel: the length of the memory behind ``values`` had two answers."""
    buffers = [("I", [0, 0, 1])]
    assert kernel_values(tmp_path, BYTES, target, buffers, 1) == [[7, 15, 7]]


@pytest.mark.parametrize("target", CASE_TARGETS)
@pytest.mark.parametrize("suffix, source", [(".cu", CUDA), (".cl", OPENCL)])
def test_other_sources(tmp_path, target, suffix, source):
    buffers = [("i", [0, 0])]
    assert kernel_values(tmp_path, source, target, buffers, 1, suffix) == [[6, 7]]
