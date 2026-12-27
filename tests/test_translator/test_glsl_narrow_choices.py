"""A choice between two values of one 8- or 16-bit integer type, which GLSL ES does not convert to ``int`` and back."""

import pytest

import crosstl
from tools.coverage import validators

METAL = """
#include <metal_stdlib>
using namespace metal;
static uchar2 pair(int j) { return j < 4 ? uchar2{uchar(j & 63), uchar(1)} : uchar2(1, j); }
static ushort3 triple(int j) { ushort3 r = j < 4 ? ushort3(j, 1, 2) : ushort3(1); return r; }
static uchar one(int j) { return j < 4 ? uchar(j) : uchar(1); }
static uint mixed(int j) { return j < 4 ? uchar(j) : -1; }
kernel void run(device uint* o [[buffer(0)]], device uchar* p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uchar q = i < 5 ? one(i) : uchar(3);
    p[i] = i < 6 ? q : p[i];
    o[i] = pair(i).x + triple(i).y + mixed(i);
}
"""
HLSL = """
RWStructuredBuffer<uint> o;
uint16_t one(uint i) { return i < 4 ? uint16_t(i) : uint16_t(1); }
uint16_t2 pair(uint i) { return i < 4 ? uint16_t2(i, 2) : uint16_t2(1, i); }
[numthreads(1, 1, 1)] void run(uint i : SV_DispatchThreadID) { o[i] = one(i) + pair(i).x; }
"""


@pytest.mark.parametrize("backend, language", [("opengl", "glsl"), ("gles", "gles")])
@pytest.mark.parametrize("name, source", [("a.metal", METAL), ("a.hlsl", HLSL)])
def test_a_choice_keeps_its_narrow_type(tmp_path, name, source, backend, language):
    path = tmp_path / name
    path.write_text(source)
    generated = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "ivec" not in generated
    if name.endswith("metal"):
        # A uchar next to an int is an int in the source too.
        assert "uint(((j < 4) ? int(bitfieldExtract(uint(j), 0, 8)) : (-1)))" in (
            generated
        )
    if validators.available(language):
        verdict = validators.validate(language, generated, "compute")
        assert verdict.accepted, verdict.log
