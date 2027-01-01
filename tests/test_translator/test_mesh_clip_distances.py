"""Clip and cull distances that a mesh shader writes, spread over members or one element at a time."""

import re

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tools.coverage import validators

VERTEX = """struct V {
    float4 p : SV_Position;
    float2 more : SV_ClipDistance1;
    float clip : SV_ClipDistance0;
    float cull : SV_CullDistance;
};
"""
MESH = VERTEX + """[outputtopology("triangle")] [numthreads(1, 1, 1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) {
        verts[i].p = float4(i, 0, 0, 1);
        verts[i].clip = i;
        verts[i].more = float2(1, 2);
        verts[i].more.y = 3;
        verts[i].cull = 1;
    }
    tris[0] = uint3(0, 1, 2);
}
"""
WHOLE = VERTEX + """[outputtopology("triangle")] [numthreads(1, 1, 1)]
void main(out vertices V verts[3], out indices uint3 tris[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) {
        V v = (V)0;
        v.more = v.p.xy + v.more.yx;
        v.more += 2;
        v.clip = v.more[1];
        verts[i] = v;
    }
    tris[0] = uint3(0, 1, 2);
}
"""
VERTEX_STAGE = VERTEX + """V main(uint i : SV_VertexID) {
    V v;
    v.p = float4(i, 0, 0, 1);
    v.clip = i;
    v.more = float2(1, 2);
    v.cull = v.more.x;
    return v;
}
"""
GLSL = """#version 450
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
layout(triangles, max_vertices = 3, max_primitives = 1) out;
out gl_MeshPerVertexEXT { vec4 gl_Position; float DISTANCE; } gl_MeshVerticesEXT[];
void main() {
    SetMeshOutputsEXT(3, 1);
    for (int i = 0; i < 3; i++) {
        gl_MeshVerticesEXT[i].gl_Position = vec4(i);
        gl_MeshVerticesEXT[i].ELEMENT = float(i);
    }
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
"""
NAMES = {"vulkan": "spirv", "opengl": "glsl", "directx": "hlsl"}


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"distances{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _accepted(code, target, stage):
    name = NAMES.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    result = validators.validate(name, code, stage)
    assert result.accepted, f"{result.log}\n{code}"


@pytest.mark.parametrize("target", ["vulkan", "opengl", "slang", "directx"])
@pytest.mark.parametrize(
    "source, stage",
    [(MESH, "mesh"), (WHOLE, "mesh"), (VERTEX_STAGE, "vertex")],
    ids=["members", "whole", "vertex"],
)
def test_distances_of_several_members(tmp_path, source, stage, target):
    _accepted(_translate(tmp_path, source, ".hlsl", target), target, stage)


def test_members_become_elements_in_the_order_of_their_numbers(tmp_path):
    code = _translate(tmp_path, MESH, ".hlsl", "opengl")
    assert "gl_MeshVerticesEXT[i].gl_ClipDistance[0] = float(i);" in code
    assert "gl_MeshVerticesEXT[i].gl_ClipDistance[2] = 3" in code
    assert "gl_MeshVerticesEXT[i].gl_CullDistance[0] = 1" in code


def test_metal_takes_the_clip_distances_of_a_vertex_shader(tmp_path):
    source = VERTEX_STAGE.replace("    float cull : SV_CullDistance;\n", "").replace(
        "    v.cull = v.more.x;\n", ""
    )
    code = _translate(tmp_path, source, ".hlsl", "metal")
    assert re.search(r"float clipDistances\s*\[\[clip_distance\]\]\s*\[3\]", code)


def test_metal_takes_a_vector_of_clip_distances(tmp_path):
    source = """struct V { float4 p : SV_Position; float2 clip : SV_ClipDistance; };
V main(uint i : SV_VertexID) { V v; v.p = i; v.clip = float2(i, 1); return v; }
"""
    code = _translate(tmp_path, source, ".hlsl", "metal")
    assert re.search(r"float clipDistances\s*\[\[clip_distance\]\]\s*\[2\]", code)


@pytest.mark.parametrize(
    "target, declared, element",
    [
        *(
            (target, "gl_ClipDistance[2]", "gl_ClipDistance[1]")
            for target in ("vulkan", "opengl", "slang", "directx", "wgsl")
        ),
        *(
            (target, "gl_PointSize", "gl_PointSize")
            for target in ("vulkan", "opengl", "slang")
        ),
    ],
)
def test_a_glsl_block_that_is_declared_again(tmp_path, target, declared, element):
    source = GLSL.replace("DISTANCE", declared).replace("ELEMENT", element)
    _accepted(_translate(tmp_path, source, ".mesh", target), target, "mesh")


def test_hlsl_has_no_point_size(tmp_path):
    source = GLSL.replace("DISTANCE", "gl_PointSize").replace("ELEMENT", "gl_PointSize")
    with pytest.raises(TranslationDiagnostic, match="gl_PointSize"):
        _translate(tmp_path, source, ".mesh", "directx")


@pytest.mark.parametrize(
    "version",
    [
        "#version 460",
        "#version 320 es\n#extension GL_EXT_clip_cull_distance : require\nprecision highp float;",
    ],
    ids=["glsl", "gles"],
)
@pytest.mark.parametrize("kind", ["Clip", "Cull"])
def test_slang_sizes_an_implicit_vertex_distance_array(tmp_path, version, kind):
    source = f"""{version}
layout(location = 0) in vec4 position;
void main() {{
    gl_Position = position;
    gl_{kind}Distance[0] = position.x;
    gl_{kind}Distance[2] = position.y;
    gl_{kind}Distance[1] = position.z;
}}
"""
    code = _translate(tmp_path, source, ".vert", "slang")
    assert re.search(rf"float \w+\[3\]\s*:\s*SV_{kind}Distance\b", code)
    for i, component in enumerate("xzy"):
        assert f"gl_{kind}Distance[{i}] = input.position.{component};" in code
    _accepted(code, "slang", "vertex")


def test_slang_refuses_an_unsized_distance_with_a_dynamic_index(tmp_path):
    source = """#version 460
layout(location = 0) in vec4 position;
void main() {
    gl_Position = position;
    gl_ClipDistance[0] = position.x;
    gl_ClipDistance[gl_VertexID] = position.y;
}
"""
    with pytest.raises(
        TranslationDiagnostic, match="gl_ClipDistance.*constant indices"
    ):
        _translate(tmp_path, source, ".vert", "slang")
