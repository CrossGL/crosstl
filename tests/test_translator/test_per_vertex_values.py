"""Fragment inputs read at the three vertices: Metal's ``vertex_value``, and structures that a vertex shader shares."""

import re
import subprocess

import pytest

import crosstl
from tests.conformance import toolchains

GLSL = """#version 460
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec3 colour[];
layout(location = 1) pervertexEXT flat in int kind[3];
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 result;
int pick(int kinds[3], int at) { return kinds[at]; }
void main() {
    vec3 total = vec3(0.0);
    for (int i = 0; i < 3; ++i) total += colour[i] * gl_BaryCoordEXT[i];
    result = vec4(total, uv.x + float(pick(kind, kind[0])));
}
"""

HLSL = """
struct Varyings {
    float4 position : SV_Position;
    nointerpolation float3 colour : COLOR;
    float2 uv : TEXCOORD0;
};
Varyings VSMain(float3 p : POSITION, float3 c : COLOR) {
    Varyings o;
    o.position = float4(p, 1);
    o.colour = c;
    o.uv = p.xy;
    return o;
}
float4 PSMain(Varyings v, float3 b : SV_Barycentrics) : SV_Target {
    float3 c = GetAttributeAtVertex(v.colour, 0) * b.x + GetAttributeAtVertex(v.colour, 1) * b.y;
    return float4(c + GetAttributeAtVertex(v.colour, 2) * b.z, v.uv.x + v.colour.r);
}
"""

METAL = """#include <metal_stdlib>
using namespace metal;
struct Output { float4 position [[position]]; float3 colour [[user(colour)]]; float2 uv; };
struct Input { float4 position [[position]]; vertex_value<float3> colour [[user(colour)]]; float2 uv; };
vertex Output vs(uint i [[vertex_id]]) {
    Output o;
    o.position = float4(i & 1, i >> 1, 0, 1);
    o.colour = float3(i);
    o.uv = float2(i);
    return o;
}
float3 at(vertex_value<float3> c, vertex_index i) { return c.get(i); }
fragment float4 fs(Input in [[stage_in]], float3 b [[barycentric_coord]]) {
    float3 c = in.colour.get(vertex_index::first) * b.x + in.colour.get(metal::vertex_index::second) * b.y;
    return float4(c + at(in.colour, vertex_index::third) * b.z, in.uv.x);
}
"""


def translated(tmp_path, source, suffix, target):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return code


def run(name, *arguments):
    tool = toolchains.tool(name)
    if not tool.available:
        pytest.skip(tool.reason)
    result = subprocess.run(
        [*map(str, tool.command), *map(str, arguments)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def compile_stages(tmp_path, code, target, stages=("vertex", "fragment")):
    """Compile each stage of ``code`` with the compiler of ``target``."""
    path = tmp_path / f"out.{target}"
    path.write_text(code, encoding="utf-8")
    module = tmp_path / "out.spv"
    if target == "opengl":
        for stage in stages:
            short = "vert" if stage == "vertex" else "frag"
            path.write_text(code.replace("gl_VertexID", "gl_VertexIndex"))
            macro = f"-DGL_{stage.upper()}_SHADER=1"
            run("glslangValidator", "-V", "-S", short, macro, path, "-o", module)
    elif target == "vulkan":
        run("spirv-as", "--target-env", "vulkan1.1", path, "-o", module)
        run("spirv-val", "--target-env", "vulkan1.1", module)
    elif target == "directx":
        for stage in stages:
            profile, entry = (
                ("vs_6_1", "VSMain") if stage == "vertex" else ("ps_6_1", "PSMain")
            )
            run("dxc", "-T", profile, "-E", entry, path)
    elif target == "wgsl":
        run("naga", path, module)


def received(code):
    """The member lists of the structures in ``code`` that hold a ``vertex_value``."""
    structs = re.findall(r"struct (\w+) \{(.*?)\n\};", code, re.S)
    return {name: members for name, members in structs if "vertex_value" in members}


def test_metal_receives_vertex_values(tmp_path):
    code = translated(tmp_path, GLSL, ".frag", "metal")
    ((name, members),) = received(code).items()
    assert re.search(r"vertex_value<float3> colour \[\[user\(locn0\)\]\];", members)
    assert re.search(r"vertex_value<int> kind \[\[user\(locn1\)\]\];", members)
    assert re.search(rf"\({name} (\w+) \[\[stage_in\]\]", code), code
    for index, vertex in enumerate(("first", "second", "third")):
        read = (
            rf"input\.colour\[{index}\] = \w+\.colour\.get\(vertex_index::{vertex}\);"
        )
        assert re.search(read, code), code
    assert "pick(input.kind, input.kind[0])" in code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "directx"])
def test_a_structure_that_the_vertex_shader_writes(tmp_path, target):
    """The vertex shader's ``colour`` became an array of three too, which no compiler took."""
    code = translated(tmp_path, HLSL, ".hlsl", target)
    compile_stages(tmp_path, code, target)
    if target == "opengl":
        assert re.search(r"flat out vec3 colour;", code), code
        assert re.search(r"pervertexEXT in vec3 colour\[3\];", code), code


def test_a_shared_structure_on_metal(tmp_path):
    code = translated(tmp_path, HLSL, ".hlsl", "metal")
    ((name, members),) = received(code).items()
    written = re.search(r"float3 colour (\[\[user\(\w+\)\]\]) \[\[flat\]\];", code)[1]
    assert f"vertex_value<float3> colour {written};" in members, code
    assert re.search(r"vertex Varyings VSMain\(", code), code
    # A plain read of the input is the value of the first vertex, as in Direct3D.
    assert re.search(r"v\.colour = \w+\.colour\[0\];", code), code


@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "directx", "metal"])
def test_metal_vertex_values_are_read(tmp_path, target):
    code = translated(tmp_path, METAL, ".metal", target)
    compile_stages(tmp_path, code, target)
    if target == "metal":
        assert "vertex_value<float3> colour [[user(colour)]];" in code
        assert re.search(r"at\(\w+\.colour, int\(2\)\)", code), code
    elif target == "directx":
        assert code.count("GetAttributeAtVertex(") == 3


def test_arrays_of_vertex_values_are_refused(tmp_path):
    source = METAL.replace(
        "vertex_value<float3> colour", "vertex_value<float3> more[2]; float3 colour"
    )
    with pytest.raises(ValueError, match="'more' is an array of Metal vertex values"):
        translated(tmp_path, source, ".metal", "opengl")


def test_a_method_called_get_stays(tmp_path):
    source = METAL.replace(
        "float3 at(",
        "struct Table { int n; int get(int i) const { return n + i; } };\nfloat3 at(",
    ).replace("return float4(c +", "Table t{4}; return float4(c + float(t.get(3)) +")
    code = translated(tmp_path, source, ".metal", "opengl")
    compile_stages(tmp_path, code, "opengl")
    assert re.search(r"n \+ i", code), code
