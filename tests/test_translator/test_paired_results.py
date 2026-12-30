"""``sincos`` and ``asuint`` of a double read their operand once, although they are written as two assignments."""

import math

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

BODY = """{
    float x = a[0] * 0.25, s, c;
    float2 v = float2(0.5, 1.5), w;
    int k = a[0];
    sincos(x, x, c); o[0] = x; o[1] = c;
    x = a[0] * 0.25;
    sincos(x, s, x); o[2] = s; o[3] = x;
    sincos(next(), s, c); o[4] = s; o[5] = c; o[6] = calls;
    sincos(v, v, w); o[7] = v.y; o[8] = w.x;
    sincos(k++, s, c); o[9] = s; o[10] = c; o[11] = k;
}
"""
SOURCES = {
    ".hlsl": (
        """RWStructuredBuffer<int> a : register(u1);
RWStructuredBuffer<float> o : register(u2);
static int calls = 0;
float next() { calls += 1; return calls; }
[numthreads(1, 1, 1)] void main() """
    ),
    ".slang": (
        """RWStructuredBuffer<int> a;
RWStructuredBuffer<float> o;
static int calls = 0;
float next() { calls += 1; return calls; }
[shader("compute")][numthreads(1, 1, 1)] void main() """
    ),
}
WORDS = """{
    uint low, high;
    asuint(next() * 1.1L, low, high);
    o[0] = calls; o[1] = float(asdouble(low, high));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_the_operand_is_read_once(tmp_path, suffix, target):
    buffers = [("i", [5]), ("f", [0.0] * 12)]
    source = SOURCES[suffix] + BODY
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    angles = [1.25, 1.25, 1]
    expected = [f(x) for x in angles for f in (math.sin, math.cos)]
    expected += [1, math.sin(1.5), math.cos(0.5), math.sin(5), math.cos(5), 6]
    assert values[1] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang"])
@pytest.mark.parametrize("suffix", SOURCES)
def test_the_words_of_a_double_come_from_one_value(tmp_path, suffix, target):
    buffers = [("i", [5]), ("f", [0.0] * 2)]
    source = SOURCES[suffix] + WORDS
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert values[1] == pytest.approx([1, 1.1])
