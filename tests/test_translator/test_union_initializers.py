"""Unions that reinterpret stored bytes, and brace lists that name the member they initialize (C11 6.7.9).

The OpenCL C importer refused to read a member of a union other than the one last written. No importer could carry
``{.f = v}``: the list reached CrossGL as it stood, which does not parse.
"""

from __future__ import annotations

import struct

import pytest

import crosstl
from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import OpenCLRecordSemanticError
from tests.test_translator.test_opencl_library_values import TARGETS, _outputs

BODY = """
  o[8] = table[1].u + table[0].u;
  word x = {.f = p[1]};
  const word y = {p[2]};
  pair s = {.b = p[3], .a = 7};
  word w[2] = {{.f = 1.0f}, {.u = 5}};
  item it = {.data = {.u = 9u}, .kind = 2};
  wide v;
  v.s[2] = 4.0f;
  o[0] = x.u;
  o[1] = y.u;
  o[2] = s.a + (uint)s.b;
  o[3] = w[0].u + w[1].u;
  o[4] = it.data.u + it.kind;
  o[5] = (uint)v.v.z;
  x.u |= 0xff;
  x.f = x.f;
  o[6] = x.u;
"""
TYPES = """
typedef struct { int a; float b; } pair;
typedef struct { int kind; word data; } item;
"""
OPENCL = f"""
typedef union {{ float f; uint u; }} word;
typedef union {{ float4 v; float s[4]; }} wide;
{TYPES}
constant word table[] = {{{{1.0f}}, {{.u = 5}}}};
__kernel void run(__global const float* p, __global uint* o) {{ {BODY}
  word z = (word){{.f = 2.0f}};
  o[7] = z.u;
}}
"""
CUDA = f"""
union word {{ float f; unsigned u; }};
union wide {{ float4 v; float s[4]; }};
typedef unsigned uint;
{TYPES}
static const word table[] = {{{{1.0f}}, {{.u = 5}}}};
__global__ void run(const float* p, unsigned* o) {{ {BODY}
  o[7] = 0x40000000;
}}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source, suffix", ((OPENCL, ".cl"), (CUDA, ".cu"), (CUDA, ".hip"))
)
def test_members_share_their_bytes(tmp_path, source, suffix, target):
    buffers = [struct.pack("<4f", 0, 1.5, -2.0, 3.0), bytes(36)]
    _, out = _outputs(tmp_path, source, suffix, target, buffers)
    one, x, y = (
        struct.unpack("<I", struct.pack("<f", value))[0] for value in (1.0, 1.5, -2.0)
    )
    expected = (x, y, 10, one + 5, 11, 4, x | 0xFF, 0x40000000, one + 5)
    assert struct.unpack("<9I", out) == expected


def test_the_functions_avoid_the_names_of_the_program(tmp_path):
    path = tmp_path / "kernel.cl"
    path.write_text(
        "typedef union { float f; uint u; } word;\n"
        "uint cgl_word_from_f(uint x) { return x; }\n"
        "__kernel void run(__global uint* o) { word x = {.f = 1.0f}; o[0] = cgl_word_from_f(x.u); }"
    )
    text = crosstl.translate(str(path), "cgl", format_output=False)
    assert "x: word = cgl_word_from_f_(1.0f);" in text


def test_a_three_component_vector_fills_four_components(tmp_path):
    path = tmp_path / "kernel.cl"
    path.write_text(
        "typedef union { int3 v; int s[3]; } triple;\n"
        "typedef union { float8 v; float s[8]; } wide;\n"
        "__kernel void run(__global int* o) { triple t; wide w; t.v = (int3)(1); w.s[1] = 1.0f; o[0] = t.s[1] + (int)w.v.s1; }"
    )
    text = crosstl.translate(str(path), "cgl", format_output=False)
    assert "@union_layout(16, 16, little_endian, opencl) struct triple" in text
    assert "@union_layout(32, 32, little_endian, opencl) struct wide" in text


BUFFERS = """
  words[1].f = 2.0f;
  o[0] = words[0].u;
  items[1].data.f = 1.0f;
  o[1] = items[1].data.u + items[1].kind;
  wides[0].s[1] = 4.0f;
  o[2] = (uint)wides[0].v.y;
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", (".cl", ".cu", ".hip"))
def test_buffers_hold_unions(tmp_path, suffix, target):
    if suffix == ".cl":
        types, space = OPENCL.partition("constant word")[0], "__global "
    else:
        types, space = CUDA.partition("static const")[0], ""
    parameters = ("word* words", "item* items", "wide* wides", "uint* o")
    listed = ", ".join(space + parameter for parameter in parameters)
    start = "__kernel" if space else "__global__"
    source = f"{types}\n{start} void run({listed}) {{ {BUFFERS} }}"
    buffers = [
        struct.pack("<2f", 1.5, 0),
        struct.pack("<4i", 1, 2, 3, 4),
        bytes(16),
        bytes(12),
    ]
    words, items, wides, out = _outputs(tmp_path, source, suffix, target, buffers)
    assert struct.unpack("<2f", words) == (1.5, 2.0)
    assert struct.unpack("<3if", items) == (1, 2, 3, 1.0)
    assert struct.unpack("<4f", wides) == (0, 4.0, 0, 0)
    assert struct.unpack("<3I", out) == (0x3FC00000, 0x3F800003, 4)


@pytest.mark.parametrize(
    "read, refused", [("*state.row", False), ("(int)state.bits", True)]
)
def test_an_opencl_union_with_a_pointer_is_read_through_the_member_last_written(
    tmp_path, read, refused
):
    path = tmp_path / "pointer.cl"
    path.write_text(f"""
typedef union State {{ global const int* row; ulong bits; }} State;
kernel void probe(global const int* input, global int* output) {{
  State state;
  state.row = input + 1;
  output[0] = {read};
}}
""")
    if refused:
        with pytest.raises(OpenCLRecordSemanticError, match="overlapping storage"):
            crosstl.translate(str(path), backend="directx", format_output=False)
    else:
        assert "input[" in crosstl.translate(
            str(path), backend="directx", format_output=False
        )
