"""Metal functions of one name that differ in the memory of a pointer, or in the number type of an argument."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

_HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

MEMORIES = _HEADER + """
struct P { float a; float b; };
float at(device const float* p, uint i) { return p[i] + 100.0f; }
float at(device float* p, uint i) { p[i] += 1.0f; return p[i] + 200.0f; }
float at(constant float* p, uint i) { return p[i] + 300.0f; }
float at(threadgroup float* p, uint i) { return p[i] + 400.0f; }
float at(thread float* p, uint i) { p[i] *= 2.0f; return p[i] + 500.0f; }
float at(const thread float* p, uint i) { return p[i] + 600.0f; }
float sum(constant P& p) { return p.a + p.b + 1000.0f; }
float sum(const thread P& p) { return p.a + p.b + 2000.0f; }
float sum(device const P& p) { return p.a + p.b + 3000.0f; }
float twice(device const float* p) { return at(p, 0) + at(p + 1, 0); }
kernel void k(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], constant float* c [[buffer(2)]],
              constant P& u [[buffer(3)]], device const P* v [[buffer(4)]]) {
  threadgroup float g[2]; g[0] = 7; g[1] = 8;
  float l[2] = {1, 2}; const float t[2] = {3, 4};
  P p = {5, 6};
  o[11] = 50;
  o[0] = at(a, 1);
  o[1] = at(o, 11);
  o[2] = at(c, 1);
  o[3] = at(g, 1);
  o[4] = at(l, 1);
  o[5] = at(t, 1);
  o[6] = sum(u);
  o[7] = sum(p) + sum(P{1, 2});
  o[8] = sum(v[1]);
  o[9] = twice(a);
  o[10] = at(&a[2], 1) + at(a + 3, 0);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_each_pointer_calls_the_function_for_its_memory(tmp_path, target):
    buffers = [
        ("f", [1, 2, 3, 4]),
        ("f", [0] * 12),
        ("f", [10, 20, 0, 0]),
        ("f", [1, 2]),
        ("f", [3, 4, 5, 6]),
    ]
    values = kernel_values(tmp_path, MEMORIES, target, buffers, 1)[1]
    assert values == [102, 251, 320, 408, 504, 604, 1003, 4014, 3011, 203, 208, 51]


@pytest.mark.parametrize("target", ["cuda", "hip", "metal"])
def test_calls_name_the_function(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(MEMORIES)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    called = [
        re.search(rf"o\[{store}\] = (\w+)\(", code).group(1) for store in range(6)
    ]
    assert len(set(called)) == 6


NUMBERS = _HEADER + """
int f(int a) { return 1; }
int f(uint a) { return 2; }
int f(float a) { return 3; }
int g(int a, float b) { return 10; }
int g(uint a, uint b) { return 20; }
int h(int a, thread int& b) { b += 1; return 7; }
int h(uint a, thread int& b) { b += 2; return 8; }
int s(int a) { return 30; }
int s(float a) { return 40; }
kernel void k(device int* o [[buffer(0)]]) {
  bool b = o[13] >= 0;
  short i = 3;
  uchar u = 4;
  int c = 0;
  o[0] = f(-1);
  o[1] = f(b);
  o[2] = f(1 + 2);
  o[3] = f(1.5f);
  o[4] = f(2u);
  o[5] = g(1, 1.5f);
  o[6] = g(3u, 2u);
  o[7] = f(i);
  o[8] = f(u);
  o[9] = s(b) + s(true);
  o[10] = h(4, c);
  o[11] = c;
  o[12] = f(~3);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_numbers_call_the_function_for_their_type(tmp_path, target):
    # HLSL finds f(-1) and f(b) ambiguous, and Slang takes f(uint) for an 8-bit number.
    values = kernel_values(tmp_path, NUMBERS, target, [("i", [0] * 14)], 1)[0]
    assert values == [1, 1, 1, 3, 2, 10, 20, 1, 1, 60, 7, 1, 1, 0]


SMALL_NUMBERS = """
int f(int a) { return 1; }
int f(uint a) { return 2; }
int f(float a) { return 3; }
int g(int a) { return 4; }
int g(float a) { return 5; }
"""
SMALL_CUDA = (
    SMALL_NUMBERS.replace("uint", "unsigned").replace("int f", "__device__ int f") + """
__global__ void k(int* o) {
  unsigned char c = (unsigned char)(o[6] + 3);
  unsigned short s = (unsigned short)(o[6] + 3);
  signed char d = (signed char)(o[6] + 3);
  o[0] = f(c); o[1] = f(s); o[2] = f(d); o[3] = g(c); o[4] = g(s); o[5] = 0;
}
"""
).replace("int g", "__device__ int g")
SMALL_SLANG = SMALL_NUMBERS + """
[[vk::binding(0)]] RWStructuredBuffer<int> o;
[numthreads(1, 1, 1)]
void main() {
  uint8_t c = uint8_t(o[6] + 3);
  uint16_t s = uint16_t(o[6] + 3);
  int8_t d = int8_t(o[6] + 3);
  o[0] = f(c); o[1] = f(s); o[2] = f(d); o[3] = g(c); o[4] = g(s); o[5] = g(uint(s));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, suffix, expected",
    [
        (SMALL_CUDA, ".cu", [1, 1, 1, 4, 4, 0]),
        (SMALL_SLANG, ".slang", [2, 2, 1, 4, 4, 4]),
    ],
    ids=["cuda", "slang"],
)
def test_small_numbers_without_a_sign(tmp_path, target, source, suffix, expected):
    # C++ promotes them to int; slangc keeps the sign, and takes a uint for an int rather than a float.
    buffers = [("i", [0] * 7)]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)[0]
    assert values == [*expected, 0]
