"""HLSL structures that lie in a buffer and also pass between the stages, in Metal output.

Metal output declares the structure of a buffer with packed members, which take no stage attribute. It gave such a
structure to the stages too, so their position and varyings had no attribute.
"""

import re

import pytest

import crosstl
from crosstl.translator.semantics.nested_stage_interfaces import (
    NestedStageInterfaceError,
)
from tests.metal_compiler import compile_where_available

VERTEX = """
struct Vertex { float4 position : SV_Position; float3 normal : NORMAL; };
"""
FACTORS = """
struct Factors { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
"""
BUFFER = "StructuredBuffer<Vertex> stored : register(t0);\n"
STAGES = {
    "vertex": (
        VERTEX
        + BUFFER
        + "Vertex main(uint id : SV_VertexID) { Vertex v = stored[id]; v.position.x += 1; return v; }"
    ),
    "fragment": (
        VERTEX
        + BUFFER
        + "float4 main(Vertex v) : SV_Target { return float4(v.normal * stored[0].normal, 1); }"
    ),
    "constant": (
        VERTEX
        + "cbuffer Block { Vertex base; };\n"
        + "Vertex main(float4 p : POSITION) { Vertex v = base; v.position += p; return v; }"
    ),
    "domain": VERTEX + BUFFER + FACTORS + """[domain("tri")]
Vertex main(Factors f, float3 at : SV_DomainLocation, const OutputPatch<Vertex, 3> patch) {
    Vertex v = stored[0];
    v.position += patch[0].position * at.x + patch[1].position * at.y + patch[2].position * at.z;
    return v;
}""",
    "geometry": VERTEX + BUFFER + """[maxvertexcount(3)]
void main(triangle Vertex input[3], inout TriangleStream<Vertex> stream) {
    for (int i = 0; i < 3; i++) { Vertex v = input[i]; v.normal *= stored[i].normal; stream.Append(v); }
}""",
    "mesh": VERTEX + BUFFER + """[outputtopology("triangle")] [numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID, out indices uint3 triangles[1], out vertices Vertex corners[3]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) corners[i] = stored[group.x * 3 + i];
    corners[0].normal = 1;
    triangles[0] = uint3(0, 1, 2);
}""",
}


def translate(tmp_path, source):
    path = tmp_path / "shader.hlsl"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    compile_where_available(tmp_path, code)
    return code


def members(code, name):
    body = re.search(rf"struct {name} \{{(.*?)\n\}};", code, re.S).group(1)
    return [line.strip() for line in body.strip().splitlines()]


@pytest.mark.parametrize("stage", STAGES)
def test_the_stages_take_a_structure_of_their_own(tmp_path, stage):
    code = translate(tmp_path, STAGES[stage])
    assert members(code, "Vertex") == [
        "packed_float4 position;",
        "packed_float3 normal;",
    ]
    own = "geometry_main_Vertex" if stage == "geometry" else "VertexInterface"
    assert members(code, own) == [
        "float4 position [[position]];",
        "float3 normal [[user(NORMAL0)]];",
    ]


def test_a_vertex_input_in_a_buffer_has_attributes(tmp_path):
    source = """
struct Input { float4 position : POSITION; float3 normal : NORMAL; };
StructuredBuffer<Input> stored : register(t0);
float4 main(Input input, uint id : SV_VertexID) : SV_Position { return input.position + stored[id].position; }
"""
    code = translate(tmp_path, source)
    assert members(code, "InputInterface") == [
        "float4 position [[attribute(0)]];",
        "float3 normal [[attribute(1)]];",
    ]


def test_metals_own_structure_serves_both(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; float3 normal; };
vertex Vertex vs(uint id [[vertex_id]], const device Vertex* stored [[buffer(0)]]) { return stored[id]; }
"""
    path = tmp_path / "shader.metal"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "Interface" not in code
    assert "float4 position [[position]];" in code


def test_a_mesh_output_in_an_expression_is_refused(tmp_path):
    source = STAGES["mesh"].replace(
        "corners[0].normal = 1;", "Vertex last = (corners[0] = stored[0]);"
    )
    with pytest.raises(NestedStageInterfaceError, match="corners"):
        translate(tmp_path, source)
