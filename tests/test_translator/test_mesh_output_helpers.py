"""Helpers that write the outputs of a GLSL mesh or task stage reach the targets that pass them to the entry only."""

import re
import shutil
import subprocess

import pytest

import crosstl

MESH = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
layout(triangles, max_vertices = 3, max_primitives = 1) out;
layout(location = 0) out vec2 uv[];
void place(int i, vec4 p) { gl_MeshVerticesEXT[i].gl_Position = p; uv[i] = p.xy; }
void corner(int i) { place(i, vec4(i, 0, 0, 1)); }
void start() { SetMeshOutputsEXT(3, 1); }
void main() {
    start();
    for (int i = 0; i < 3; i++) corner(i);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_MeshPrimitivesEXT[0].gl_PrimitiveID = 3;
}
"""
TASK = """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
struct Work { uint count; };
taskPayloadSharedEXT Work work;
void fill(uint n) { work.count = n; }
void main() { fill(4u); EmitMeshTasksEXT(1, 1, 1); }
"""


def _translate(tmp_path, source, name, target):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(tmp_path, command, *tools):
    if any(shutil.which(tool) is None for tool in tools):
        pytest.skip(f"needs {' and '.join(tools)}")
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("target", ["directx", "metal", "slang", "wgsl", "rust"])
def test_the_helper_is_written_out_in_the_entry(tmp_path, target):
    code = _translate(tmp_path, MESH, "shader.mesh", target)
    assert not re.search(r"\b(place|corner|start)\(", code)


def test_hlsl_with_helpers_compiles(tmp_path):
    code = _translate(tmp_path, MESH, "shader.mesh", "directx")
    (tmp_path / "out.hlsl").write_text(code, encoding="utf-8")
    command = ["dxc", "-T", "ms_6_6", "-E", "MSMain", "out.hlsl"]
    _check(tmp_path, command, "dxc")


def test_spirv_with_helpers_is_valid(tmp_path):
    code = _translate(tmp_path, MESH, "shader.mesh", "vulkan")
    (tmp_path / "out.spvasm").write_text(code, encoding="utf-8")
    environment = ["--target-env", "vulkan1.3"]
    _check(
        tmp_path,
        ["spirv-as", *environment, "out.spvasm", "-o", "out.spv"],
        "spirv-as",
    )
    _check(tmp_path, ["spirv-val", *environment, "out.spv"], "spirv-val")


def test_wgsl_with_helpers_is_valid(tmp_path):
    code = _translate(tmp_path, MESH, "shader.mesh", "wgsl")
    (tmp_path / "out.wgsl").write_text(code, encoding="utf-8")
    _check(tmp_path, ["naga", "out.wgsl"], "naga")


@pytest.mark.parametrize("target", ["directx", "metal", "slang"])
def test_a_helper_fills_the_task_payload(tmp_path, target):
    code = _translate(tmp_path, TASK, "shader.task", target)
    assert "fill(" not in code
    assert re.search(r"\.count = (4u?|n\w*);", code)
