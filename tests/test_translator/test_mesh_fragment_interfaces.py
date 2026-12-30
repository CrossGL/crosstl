"""The interface between a mesh stage and its fragment stage in GLSL and SPIR-V output.

See :mod:`crosstl.translator.semantics.mesh_primitive_inputs` and
:mod:`crosstl.translator.semantics.nested_stage_interfaces`.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Corner { float4 position [[position]]; float3 normal; };
struct Face { float3 color; float shade; };
struct Inputs { Corner corner; Face face; };
constant float3 shade = float3(1, 0, 0);
static float3 tint(float x) { return shade * x; }
[[mesh]] void meshMain(mesh<Corner, Face, 3, 1, topology::triangle> output, uint lane [[thread_index_in_threadgroup]]) {
    output.set_primitive_count(1);
    for (uint i = 0; i < 3; i++) {
        Corner corner;
        float4 position = float4(i & 1, i >> 1, 0, 1);
        float3 normal = tint(float(i));
        corner.position = position;
        corner.normal = normal;
        output.set_vertex(i, corner);
        output.set_index(i, i);
    }
    Face face;
    face.color = tint(0.5);
    face.shade = 1;
    output.set_primitive(0, face);
}
fragment float4 pixelMain(Inputs in [[stage_in]]) {
    return float4(in.corner.normal * in.face.color, in.corner.position.x * in.face.shade);
}
"""

HLSL = """
struct Corner { float4 position : SV_Position; float3 normal : NORMAL; };
struct Face { float3 color : COLOR0; uint id : FACE; uint layer : SV_RenderTargetArrayIndex; };
struct Inputs { float4 position : SV_Position; float3 n : NORMAL; float3 c : COLOR0; uint id : FACE; };
[numthreads(1, 1, 1)] [outputtopology("triangle")]
void meshMain(out vertices Corner corners[3], out indices uint3 triangles[1], out primitives Face faces[1]) {
    SetMeshOutputCounts(3, 1);
    for (uint i = 0; i < 3; i++) {
        float3 normal = float3(i, 0, 1);
        corners[i].position = float4(i & 1, i >> 1, 0, 1);
        corners[i].normal = normal;
    }
    triangles[0] = uint3(0, 1, 2);
    faces[0].color = 1;
    faces[0].id = 7;
    faces[0].layer = 0;
}
float4 pixelMain(Inputs i) : SV_Target { return float4(i.n * i.c, i.id); }
"""


def _translate(tmp_path, source, entry, backend="opengl"):
    path = tmp_path / ("mesh.metal" if "metal_stdlib" in source else "mesh.hlsl")
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(
        str(path), backend=backend, entry_point=entry, format_output=False
    )


def _run(*command):
    if shutil.which(command[0]) is None:
        return
    result = subprocess.run(
        [str(part) for part in command], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _locations(code, direction):
    """Name -> (location, per primitive) of the interface variables of a GLSL shader."""
    found = re.findall(
        rf"^(?:layout\(location = |CROSSGL_LOCATION\()(\d+)\) ([\w ]*)\b{direction} [\w ]*?(\w+)(?:\[\w+\])?;",
        code,
        re.M,
    )
    return {
        name: (int(place), "perprimitiveEXT" in rest) for place, rest, name in found
    }


@pytest.mark.parametrize("source", [METAL, HLSL], ids=["metal", "hlsl"])
def test_the_glsl_stages_link(tmp_path, source):
    shaders = {
        "mesh": _translate(tmp_path, source, "meshMain"),
        "frag": _translate(tmp_path, source, "pixelMain"),
    }
    assert "gl_MeshVerticesEXT[i].gl_Position = " in shaders["mesh"]
    outputs = _locations(shaders["mesh"], "out")
    inputs = _locations(shaders["frag"], "in")
    assert sorted(primitive for _place, primitive in outputs.values()) == [0, 1, 1]
    assert sorted(inputs.values()) == sorted(outputs.values())
    # The names that a local or a constant of the shader has are not taken by an output.
    assert "normal" not in outputs and "shade" not in outputs
    files = []
    for stage, code in shaders.items():
        files.append(tmp_path / f"shader.{stage}")
        files[-1].write_text(code, encoding="utf-8")
    target = ("--target-env", "vulkan1.2", "-o", tmp_path / "linked.spv")
    _run("glslangValidator", "-l", *target, *files)


@pytest.mark.parametrize("source", [METAL, HLSL], ids=["metal", "hlsl"])
def test_the_vulkan_modules_agree_on_the_primitive_values(tmp_path, source):
    for entry in ("meshMain", "pixelMain"):
        code = _translate(tmp_path, source, entry, "vulkan")
        assert len(re.findall(r"OpDecorate %\S+ PerPrimitiveEXT", code)) >= 2
        if entry == "meshMain":
            assert "BuiltIn Position" in code
        text, module = tmp_path / "shader.spvasm", tmp_path / "shader.spv"
        text.write_text(code, encoding="utf-8")
        if shutil.which("spirv-as") and shutil.which("spirv-val"):
            _run("spirv-as", "--target-env", "vulkan1.2", text, "-o", module)
            _run("spirv-val", "--target-env", "vulkan1.2", module)


def test_a_fragment_stage_that_a_vertex_stage_feeds_too_interpolates(tmp_path):
    source = METAL + "vertex Inputs vertexMain() { Inputs o; return o; }\n"
    assert "perprimitive" not in _translate(tmp_path, source, "pixelMain")


def test_other_programs_keep_their_inputs(tmp_path):
    source = HLSL[: HLSL.index("[numthreads")] + HLSL[HLSL.index("float4 pixelMain") :]
    code = _translate(tmp_path, source, "pixelMain")
    assert "perprimitive" not in code and "GL_EXT_mesh_shader" not in code


def test_the_vulkan_locations_follow_the_declarations(tmp_path):
    """They followed the order of the first writes, and a matrix took one location."""
    source = """
struct Corner { float4 p : SV_Position; float3x3 basis : BASIS; float2 uv : UVS; float3 n : NRM; };
struct Face { float4 color : TINT; [[vk::location(9)]] float gain : GAIN; float shade : SHADE; };
[numthreads(3, 1, 1)] [outputtopology("triangle")]
void main(
    uint i : SV_GroupIndex, out vertices Corner v[3], out primitives Face f[1], out indices uint3 t[1]
) {
    SetMeshOutputCounts(3, 1);
    f[0].shade = 3; f[0].gain = 2; f[0].color = 1;
    v[i].n = 1; v[i].uv = i; v[i].basis = (float3x3)1; v[i].p = float4(i, 0, 0, 1);
    if (i == 0) t[0] = uint3(0, 1, 2);
}
"""
    code = _translate(tmp_path, source, "main", "vulkan")
    names = dict(re.findall(r'^OpName (%\S+) "(\w+)"', code, re.M))
    locations = {
        names[variable].rsplit("_", 1)[-1]: int(location)
        for variable, location in re.findall(
            r"^OpDecorate (%\S+) Location (\d+)", code, re.M
        )
    }
    assert locations == {
        **{"basis": 0, "uv": 3, "n": 4},
        **{"color": 5, "gain": 9, "shade": 6},
    }
