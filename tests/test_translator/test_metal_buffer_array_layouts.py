"""Bytes and values of the buffers in arrays of buffers, in Metal output.

An array whose length the host decides holds one pointer per buffer. The layout that the source gives the buffers
places the elements behind each pointer, and not the pointers themselves.
"""

import re

import pytest

import crosstl
from crosstl.translator.codegen.metal_codegen import UnsupportedMetalFeatureError
from tests.metal_compiler import compile_where_available


def _metal(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source.lstrip(), encoding="utf-8")
    text = crosstl.translate(str(path), "metal", format_output=False)
    compile_where_available(tmp_path, text)
    return " ".join(re.sub(r"(?<=\w)\s*\*\s*(?=[a-z]\w*[;,)\s])", "* ", text).split())


HLSL = """
struct Vertex {{ float3 position; float2 uv; }};
RWStructuredBuffer<Vertex> meshes[{size}] : register(u0, space1);
RWStructuredBuffer<float3> points[{size}] : register(u0, space2);
RWStructuredBuffer<float3x3> turns[{size}] : register(u0, space3);
RWStructuredBuffer<bool> marks[{size}] : register(u0, space4);
[numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) {{
    float3 point = points[id.x][id.y];
    points[id.x][id.z] = point * 2;
    points[1][id.y] += point;
    points[1][id.y].z *= 3;
    turns[id.x][id.y] = turns[1][2] * 2;
    meshes[id.x][id.y].position = mul(turns[id.x][3], point);
    meshes[id.x][id.y].uv.x = turns[1][id.y][1][2];
    marks[id.x][3] = !marks[id.x][2];
}}
"""


@pytest.mark.parametrize("size, member", [("", ".elements"), ("2", "")])
def test_elements_have_the_layout_of_structured_buffers(tmp_path, size, member):
    metal = _metal(tmp_path, "arrays.hlsl", HLSL.format(size=size))

    vertex = metal[metal.index("struct Vertex {") :].split("}", 1)[0]
    assert "packed_float3 position; packed_float2 uv;" in vertex
    for statement in (
        "float3 point = float3(points[id.x]@[id.y]);",
        "points[id.x]@[id.z] = point * 2;",
        "points[1]@[id.y] += point;",
        "points[1]@[id.y].z *= 3;",
        "marks[id.x]@[3] = !bool(marks[id.x]@[2]);",
        "turns[id.x]@[id.y] = crosstl_hlsl_structured_float3x3_store("
        "crosstl_hlsl_structured_float3x3_load(turns[1]@[2]) * float(2));",
        "meshes[id.x]@[id.y].uv.x = "
        "crosstl_hlsl_structured_float3x3_load(turns[1]@[id.y])[2][1];",
    ):
        assert statement.replace("@", member) in metal, statement


def test_matrix_scale_uses_the_element_type_without_repeating_the_factor(tmp_path):
    metal = _metal(
        tmp_path,
        "scale.hlsl",
        """
        RWStructuredBuffer<float3x3> b;
        [numthreads(1, 1, 1)] void CSMain(uint3 id : SV_DispatchThreadID) {
            float3x3 x = b[0];
            uint n = 3;
            float3x3 y = (x * 2 + n++ * x) / 4;
            y *= id.y / 2;
            y /= id.x + 2;
            b[1] = y * 0.5;
        }
        """,
    )
    assert "(x * float(2) + float(n++) * x) / float(4)" in metal
    assert metal.count("n++") == 1
    assert "y *= float(id.y / 2);" in metal
    assert "y /= float(id.x + 2);" in metal
    assert "crosstl_hlsl_structured_float3x3_store(y * 0.5)" in metal


def test_a_matrix_is_declared_before_the_structure_that_points_to_it(tmp_path):
    metal = _metal(tmp_path, "arrays.hlsl", HLSL.format(size=""))

    storage = "crosstl_hlsl_structured_float3x3"
    assert f"struct turns_slot {{ device {storage}* elements; }};" in metal
    assert metal.count(f"struct {storage} {{") == 1
    assert metal.index(f"struct {storage} {{") < metal.index("struct turns_slot {")
    assert "struct points_slot { device packed_float3* elements; };" in metal


GLSL = """
#version 460
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = 1) in;
struct Vertex {{ vec3 position; vec2 uv; }};
layout(set = 1, binding = 0, {layout}) buffer Vertices {{ Vertex vertices[]; }} meshes[];
layout(set = 2, binding = 0, {layout}) buffer Block {{ vec3 center; float radius; Vertex corners[2]; }} blocks[];
layout(set = 0, binding = 0) buffer Out {{ float values[]; }};
void main() {{
    uint i = gl_GlobalInvocationID.x;
    values[i] = meshes[nonuniformEXT(i)].vertices[i].uv.x + blocks[nonuniformEXT(i)].radius;
    blocks[i].center = meshes[0].vertices[i].position;
}}
"""


@pytest.mark.parametrize("layout", ["scalar", "std430"])
def test_blocks_keep_the_layout_they_declare(tmp_path, layout):
    metal = _metal(tmp_path, "blocks.comp", GLSL.format(layout=layout))

    block = metal[metal.index("struct Block {") :].split("}", 1)[0]
    assert "packed_float3 center; float radius; Vertex corners[2];" in block
    vertex = metal[metal.index("struct Vertex {") :].split("}", 1)[0]
    if layout == "scalar":
        assert vertex.endswith("packed_float3 position; packed_float2 uv; ")
    else:
        assert "packed_float3 position; char _pad1[4]; float2 uv;" in vertex
    assert ".elements[0].radius" in metal


def test_one_structure_cannot_have_two_layouts(tmp_path):
    source = GLSL.format(layout="scalar").replace(
        "2, binding = 0, scalar", "2, binding = 0, std430"
    )

    with pytest.raises(UnsupportedMetalFeatureError, match="Cannot reproduce"):
        _metal(tmp_path, "blocks.comp", source)
