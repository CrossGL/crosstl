"""Vertex and instance indices that include the draw's base, in HLSL and Slang output that reads the base."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.project.directx_toolchain import dxc_profile_for_source

METAL = """#include <metal_stdlib>
using namespace metal;
struct VOut { float4 position [[position]]; };
vertex VOut vmain(uint vid [[vertex_id]], uint iid [[instance_id]],
                  uint base [[base_vertex]], uint first [[base_instance]]) {
    VOut out;
    out.position = float4(vid - base, iid - first, vid, iid);
    return out;
}
"""
GLSL = """#version 460
void main() {
    gl_Position = vec4(gl_VertexID - gl_BaseVertex, gl_InstanceID, gl_BaseInstance, 1);
}
"""
VULKAN = """#version 460
void main() { gl_Position = vec4(gl_VertexIndex, gl_InstanceIndex, gl_BaseInstance, 1); }
"""
NO_BASE = """#version 460
void main() { gl_Position = vec4(gl_VertexIndex, gl_InstanceIndex, 0, 1); }
"""
HLSL = """
struct Input { uint id : SV_VertexID; int base : SV_StartVertexLocation; };
float4 main(Input input, uint i : SV_InstanceID) : SV_Position {
    return float4(input.id, input.base, i, 1);
}
"""
VERTEX_SUM = r"(\w*[vV]ertex\w*|vid_index)\)? \+ (?:uint\()?(\w*[bB]ase\w*)"


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def compile_hlsl(tmp_path, code, expected="vs_6_8"):
    profile = dxc_profile_for_source("vs_6_0", code)
    assert profile == expected
    if shutil.which("dxc") is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "out.hlsl"
    path.write_text(code)
    result = subprocess.run(
        ["dxc", "-T", profile, "-E", "VSMain", str(path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("backend", ["directx", "slang"])
@pytest.mark.parametrize(
    "source, name",
    [(METAL, "in.metal"), (GLSL, "in.vert"), (VULKAN, "in.vert")],
    ids=["metal", "opengl", "vulkan"],
)
def test_index_adds_the_base_vertex_the_shader_can_read(
    source, name, backend, tmp_path
):
    code = translate(tmp_path, source, name, backend)
    assert "SV_StartVertexLocation" in code
    assert re.search(VERTEX_SUM, code), code
    if backend == "directx":
        compile_hlsl(tmp_path, code)


def test_metal_instance_index_adds_the_base_instance(tmp_path):
    code = translate(tmp_path, METAL, "in.metal", "directx")
    assert "uint iid = (iid_index + uint(first));" in code
    compile_hlsl(tmp_path, code)


def test_opengl_instance_id_already_excludes_the_base(tmp_path):
    code = translate(tmp_path, GLSL, "in.vert", "directx")
    assert not re.search(r"InstanceID\w*\)* \+", code)


def test_shader_without_draw_bases_keeps_the_lower_shader_model(tmp_path):
    code = translate(tmp_path, NO_BASE, "in.vert", "directx")
    assert "SV_VertexID" in code and "SV_InstanceID" in code
    assert "SV_Start" not in code
    compile_hlsl(tmp_path, code, "vs_6_0")


def test_direct3d_indices_round_trip_unchanged(tmp_path):
    code = translate(tmp_path, HLSL, "in.hlsl", "directx")
    assert "input.id +" not in code
    assert "SV_StartVertexLocation" in code
    compile_hlsl(tmp_path, code)
