"""The by-value arguments of an OpenCL C kernel are read at the offsets OpenCL C gives them.

A target without kernel arguments reads them from a ``<kernel>_Args`` block. std140 places a scalar in the padding of
a three-component vector before it and rounds a structure up to 16 bytes, which OpenCL C does not.
"""

from __future__ import annotations

import pytest

import crosstl

KERNEL = """
typedef struct { float a; float3 v; float b; } Item;
typedef struct { float a; float b; } Pair;
__kernel void k(__global float* o, ARGUMENTS) { o[get_global_id(0)] = VALUE; }
"""


def _translate(tmp_path, arguments, value, target):
    path = tmp_path / "kernel.cl"
    path.write_text(KERNEL.replace("ARGUMENTS", arguments).replace("VALUE", value))
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_structure_with_a_three_component_vector_is_read_where_the_host_wrote_it(
    tmp_path,
):
    glsl = _translate(tmp_path, "Item it, float s", "it.v.y + it.b + s", "opengl")
    assert "it.v = uintBitsToFloat(crossgl_cbuffer_registers[1].xyz);" in glsl
    assert "it.b = uintBitsToFloat(crossgl_cbuffer_registers[2].x);" in glsl
    assert "s = uintBitsToFloat(crossgl_cbuffer_registers[3].x);" in glsl


def test_an_argument_follows_a_vector_and_a_structure_without_std140_rules(tmp_path):
    hlsl = _translate(tmp_path, "float3 w, float s", "w.z + s", "directx")
    assert "float s : packoffset(c1);" in hlsl
    glsl = _translate(tmp_path, "Pair p, float s", "p.b + s", "opengl")
    assert "s = uintBitsToFloat(crossgl_cbuffer_registers[0].z);" in glsl


@pytest.mark.parametrize("target", ["opengl", "directx", "wgsl"])
def test_scalars_and_whole_vectors_keep_the_plain_block(tmp_path, target):
    code = _translate(
        tmp_path, "float s, uint n, float4 w, float2 u", "s + n + w.w + u.y", target
    )
    assert "registers" not in code
