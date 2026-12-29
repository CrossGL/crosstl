"""Slang-generated Vulkan vertex IDs include the first vertex only when the original input did."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl


def _translate(tmp_path, source, suffix, backend="slang"):
    path = tmp_path / f"in.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend)


ES = """#version 320 es
layout(location=0) in vec4 pos;
void main() { gl_Position = pos * 2.0 + vec4(float(gl_VertexID), 0.0, 0.0, 0.0); }
"""
VULKAN = """#version 460
int readIndex() { return gl_VertexIndex; }
void main() { gl_Position = vec4(float(readIndex()), 0.0, 0.0, 1.0); }
"""
HLSL = """float4 main(uint v : SV_VertexID) : SV_Position {
    return float4(float(v), 0.0, 0.0, 1.0);
}"""
MEMBER = """shader S {
    struct Input { uint id @gl_VertexIndex; };
    vertex {
        vec4 main(Input s) @gl_Position {
            return vec4(float(s.id), 0.0, 0.0, 1.0);
        }
    }
}"""


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("source", [ES, VULKAN], ids=["es", "vulkan-helper"])
def test_named_reads_keep_the_original_vertex_index(tmp_path, source, saved):
    suffix = "vert"
    if saved:
        source = _translate(tmp_path, source, suffix, "cgl")
        suffix = "cgl"
    code = _translate(tmp_path, source, suffix)
    assert len(re.findall(r"OpLoad\s+builtin\(VertexIndex\s*:\s*int\)", code)) == 1
    assert code.count("crosstl_vertex_index(") == 2
    assert "SV_VertexID" in code
    assert "SV_StartVertexLocation" not in code


def test_rebase_only_an_inclusive_member(tmp_path):
    code = _translate(tmp_path, MEMBER, "cgl")
    assert "s.id = uint(crosstl_vertex_index(s.id))" in code
    assert code.count("SV_VertexID") == 1


def test_keep_a_user_function_with_the_same_name(tmp_path):
    code = _translate(
        tmp_path,
        """shader S {
            int crosstl_vertex_index(int v) { return v * 2; }
            vertex {
                vec4 main(int v @gl_VertexID) @gl_Position {
                    return vec4(float(crosstl_vertex_index(v)), 0.0, 0.0, 1.0);
                }
            }
        }""",
        "cgl",
    )
    assert "crosstl_vertex_index(v)" in code
    assert re.search(r"int v = crosstl_vertex_index_\d+\(v_index\)", code)


@pytest.mark.parametrize("suffix", ["hlsl", "slang"])
def test_direct3d_input_still_excludes_the_base(tmp_path, suffix):
    source = HLSL if suffix == "hlsl" else '[shader("vertex")]\n' + HLSL
    code = _translate(tmp_path, source, suffix)
    assert "SV_VertexID" in code
    assert "__target_switch" not in code
    assert "StartVertexLocation" not in code


def _run(tmp_path, *command):
    if not shutil.which(command[0]):
        pytest.skip(f"{command[0]} is unavailable")
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _compile(tmp_path, source, suffix, target, optimization="-O0"):
    code = _translate(tmp_path, source, suffix)
    (tmp_path / "shader.slang").write_text(code, encoding="utf-8")
    _run(
        tmp_path,
        "slangc",
        "shader.slang",
        "-target",
        target,
        "-entry",
        "main",
        "-stage",
        "vertex",
        optimization,
        "-o",
        f"out.{target}",
    )


@pytest.mark.parametrize("level", ["-O0", "-O3"])
@pytest.mark.parametrize(
    "source,suffix,relative",
    [(ES, "vert", False), (MEMBER, "cgl", False), (HLSL, "hlsl", True)],
    ids=["es", "member", "direct3d"],
)
def test_spirv_uses_the_base_only_for_relative_ids(
    tmp_path, level, source, suffix, relative
):
    _compile(tmp_path, source, suffix, "spirv", level)
    _run(tmp_path, "spirv-val", "--target-env", "vulkan1.2", "out.spirv")
    text = _run(tmp_path, "spirv-dis", "out.spirv")
    assert text.count("BuiltIn VertexIndex") == 1
    assert ("BuiltIn BaseVertex" in text) == relative
    assert ("OpISub" in text) == relative


def test_generated_hlsl_keeps_the_lower_shader_model(tmp_path):
    _compile(tmp_path, ES, "vert", "hlsl")
    _run(tmp_path, "dxc", "-E", "main", "-T", "vs_6_6", "-Fo", "out.dxil", "out.hlsl")


def test_slang_glsl_route_restores_the_base(tmp_path):
    _compile(tmp_path, ES, "vert", "glsl")
    text = (tmp_path / "out.glsl").read_text(encoding="utf-8")
    assert text.count("gl_BaseVertex") == 2 and "gl_VertexIndex" in text
    _run(tmp_path, "glslangValidator", "-V", "-S", "vert", "out.glsl")
