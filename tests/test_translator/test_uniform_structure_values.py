"""Whole structures read from ``constant`` references: copied, chosen, returned and listed.

The expected values follow from the inputs: ``f`` is ``{5, 6}``, ``g.f`` is ``{8, 9}``.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

STRUCTURES = """
#include <metal_stdlib>
using namespace metal;
struct F { float x; uint y; };
struct G { F f; float4 c[2]; uint n; };
"""

WHOLE = STRUCTURES + """
F pick(constant F& a, device const F& b, bool c) { return c ? a : b; }
F next(F a) { a.y += 1; return a; }
F inner(constant G& g) { return g.f; }
G whole(constant G& g) { return g; }
kernel void k(device F* o [[buffer(0)]], device G* p [[buffer(1)]],
              constant F& f [[buffer(2)]], constant G& g [[buffer(3)]],
              uint n [[thread_position_in_grid]]) {
  o[0] = pick(f, o[3], n == 0);
  o[1] = next(f);
  o[2] = inner(g);
  p[0] = whole(g);
  p[1] = n > 3 ? p[0] : g;
  o[4] = n > 3 ? f : g.f;
  o[5].x = (n < 1 ? f : o[0]).x;
  G h; h = g; h.f = f; p[2] = h;
  F w = n == 0 ? f : next(f); o[6] = w;
  device F& r = o[7]; r = f;
}
"""

LISTS = STRUCTURES + """
struct H { F a; F b[2]; };
float sum(thread const F& a, thread F& b) {
  F t[2] = { a, b }; H h = { a, { b, a } }; b.x++;
  return t[0].x + t[1].x * 10 + h.b[0].x * 100 + h.b[1].x * 1000 + h.a.x * 10000;
}
uint top(constant F& a) { H h = { a, { a, a } }; return h.a.y + h.b[1].y; }
float4 color(constant G& g) { return (g.n > 2 ? g : g).c[1]; }
kernel void k(device float* o [[buffer(0)]], device F* d [[buffer(1)]],
              constant F& f [[buffer(2)]], constant G& g [[buffer(3)]],
              uint n [[thread_position_in_grid]]) {
  F s = f; F r = { 2, 3 };
  o[0] = sum(s, r); o[1] = r.x; o[2] = top(f);
  G gs[2] = { g, g }; o[3] = gs[1].c[1].y + gs[0].n;
  H h = { f, { g.f, d[0] } }; o[4] = h.a.x; o[5] = h.b[0].x; o[6] = h.b[1].x;
  o[7] = (n == 0 ? g : gs[1]).c[n + 1].x; o[8] = (n == 0 ? f : g.f).y;
  device F& e = d[1]; F u[2] = { e, d[0] }; o[9] = u[0].x + u[1].x * 10;
  o[10] = color(g).z;
  F t[2] = { f, f }; o[11] = t[0].y + t[1].x * 10;
}
"""


def _bits(*values):
    """Whole numbers and floats as the words of a buffer."""
    import struct

    return [
        (
            struct.unpack("I", struct.pack("f", value))[0]
            if isinstance(value, float)
            else value
        )
        for value in values
    ]


F_WORDS = _bits(5.0, 6, 0, 0)
G_WORDS = _bits(8.0, 9, 0, 0, *map(float, range(1, 9)), 3, 0, 0, 0)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_whole_structures_are_copied(tmp_path, target):
    buffers = [("I", [0] * 16), ("I", [0] * 48), ("I", F_WORDS), ("I", G_WORDS)]
    o, p, *_uniforms = kernel_values(tmp_path, WHOLE, target, buffers, 1)
    five, eight = F_WORDS[0], G_WORDS[0]
    # fmt: off
    assert list(o) == [five, 6, five, 7, eight, 9, 0, 0, eight, 9, five, 0, five, 6, five, 6]
    # fmt: on
    assert list(p) == [*G_WORDS, *G_WORDS, *F_WORDS[:2], *G_WORDS[2:]]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_structures_in_lists(tmp_path, target):
    elements = _bits(7.0, 0, 9.0, 0)
    buffers = [("f", [0] * 12), ("I", elements), ("I", F_WORDS), ("I", G_WORDS)]
    values = kernel_values(tmp_path, LISTS, target, buffers, 1)[0]
    assert list(values) == [55225, 3, 12, 9, 5, 8, 7, 5, 6, 79, 7, 56]


def _translated(tmp_path, body, target):
    path = tmp_path / "kernel.metal"
    path.write_text(
        f"{STRUCTURES}kernel void k(device F* o [[buffer(0)]], constant F& f [[buffer(1)]], "
        f"constant G& g [[buffer(2)]], uint n [[thread_position_in_grid]]) {{ {body} }}"
    )
    text = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", text)


def test_opengl_builds_the_chosen_structure_from_the_block(tmp_path):
    text = _translated(tmp_path, "o[0] = n > 3 ? o[1] : f;", "opengl")
    # The block has a name of its own, beside the structure of the buffer.
    assert "uniform F_f {" in text and "struct F {" in text
    assert "F(f.x, f.y)" in text


def test_hlsl_lists_a_constant_buffer_as_one_structure(tmp_path):
    text = _translated(tmp_path, "F t[2] = { f, g.f }; o[0] = t[n & 1];", "directx")
    assert "F t[2] = {(F)f, g.f};" in text


def test_hlsl_reads_a_member_in_both_branches(tmp_path):
    text = _translated(tmp_path, "o[0].x = (n > 3 ? f : g.f).x;", "directx")
    assert re.search(r"\? f\.x : g\.f\.x\)", text)
