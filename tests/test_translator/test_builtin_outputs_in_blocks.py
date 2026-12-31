"""Built-in functions that write a result into an argument, when the argument lies in a GLSL block."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values, run_code

TARGETS = ["vulkan", "directx", "opengl", "wgsl", "slang", "metal"]

ARRAYS = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 { uint u[]; };
layout(std430, binding = 1) buffer B1 { int i[]; };
layout(std430, binding = 2) buffer B2 { uint o[]; };
layout(std430, binding = 3) buffer B3 { int s[]; };
void main() {
  o[0] = uaddCarry(u[0], u[1], o[1]);
  o[2] = usubBorrow(u[0], u[1], o[3]);
  umulExtended(u[0], u[1], o[4], o[5]);
  imulExtended(i[0], i[1], s[0], s[1]);
  float m = frexp(3.5, s[2]);
  uint c;
  o[6] = uaddCarry(u[0], u[1], c) + c;
}
"""

MEMBERS = """#version 460
layout(local_size_x = 1) in;
struct S { float a; uint c; vec2 w; ivec2 e; };
layout(std430, binding = 0) buffer B0 { uint u[]; };
layout(std430, binding = 1) buffer B2 { S s[2]; float t; vec3 v; uvec2 c2; int k[]; } b;
int n = 0;
int nx() { return n++; }
void main() {
  float m = modf(3.75, b.t);
  b.v.x = m;
  vec2 q = modf(vec2(2.5, -1.25), b.s[nx()].w);
  b.v.yz = q;
  q = frexp(vec2(8.0, 0.75), b.s[1].e);
  b.s[1].w = q;
  b.s[0].c = uaddCarry(u[0], u[1], b.s[1].c) + 1u;
  b.k[nx() + 1] = 7;
  uvec2 r = uaddCarry(uvec2(u[0]), uvec2(u[1], 0u), b.c2);
  b.s[1].a = float(r.x);
  frexp(48.0, b.s[0].e.y);
  modf(9.5, b.s[0].a);
}
"""


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


MEMBER_WORDS = [
    # s[0]: a, c, w, e
    _bits(9.0), 7, _bits(2.0), _bits(-1.0), 0, 6,
    # s[1]
    _bits(6.0), 1, _bits(0.5), _bits(0.75), 4, 0,
    # t, padding, v, padding, c2, k
    _bits(3.0), 0, 0, 0, _bits(0.75), _bits(0.5), _bits(-0.25), 0, 1, 0, 0, 0, 7, 0, 0, 0,
]  # fmt: skip


def _values(tmp_path, source, target, buffers):
    if target == "glsl":
        return run_code(tmp_path, "glsl", source, buffers, 1)
    suffix, options = ".comp", {}
    if target == "metal":
        path = tmp_path / "program.comp"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False)
        target, suffix = "vulkan", ".metal"
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    return kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
        **options,
    )


@pytest.mark.parametrize("target", ["glsl", *TARGETS])
def test_results_in_the_arrays_of_blocks(tmp_path, target):
    buffers = [
        ("I", [2**32 - 1, 7]),
        ("i", [-5, 2000000000]),
        ("I", [0] * 8),
        ("i", [0] * 4),
    ]
    found = _values(tmp_path, ARRAYS, target, buffers)
    assert list(found[2]) == [6, 1, 2**32 - 8, 0, 6, 2**32 - 7, 7, 0]
    product = -5 * 2000000000
    low = (product + 2**31) % 2**32 - 2**31
    assert list(found[3]) == [product >> 32, low, 2, 0]


@pytest.mark.parametrize("target", ["glsl", *TARGETS])
def test_results_in_the_members_of_blocks(tmp_path, target):
    buffers = [("I", [2**32 - 1, 7]), ("I", [0] * len(MEMBER_WORDS))]
    found = _values(tmp_path, MEMBERS, target, buffers)
    assert list(found[1]) == MEMBER_WORDS
