"""A brace list that is an argument of a function is the constructor call of the parameter's type."""

import pytest

from tests.test_translator.test_memory_views import TARGETS, _results, _translate

METAL = """
#include <metal_stdlib>
using namespace metal;
struct P { float a; float2 b; };
static uint sum(const ulong4 s) { return uint(s.x + s.y * 10 + s.z * 100 + s.w * 1000); }
static float total(P p, float2 k) { return p.a + p.b.x * 10 + p.b.y * 100 + k.x * 1000 + k.y * 10000; }
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    ulong s = o[0];
    o[1] = sum({s, i, 1, 1});
    o[2] = uint(total({1.0, 2.0, 3.0}, {4.0, 5.0}));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_brace_list_arguments(tmp_path, target):
    (words,) = _results(tmp_path, target, METAL, ".metal", [[5, 0, 0]])
    assert words == [5, 5 + 100 + 1000, 54321]


@pytest.mark.parametrize(
    "target, vector",
    [("opengl", "vec2(4.0, 5.0)"), ("directx", "float2(4.0, 5.0)")]
    + [("cuda", "make_float2(4.0f, 5.0f)"), ("metal", "{4.0, 5.0}")],
)
def test_the_spelling_of_a_vector_argument(tmp_path, target, vector):
    assert vector in _translate(tmp_path, METAL, target, ".metal")
