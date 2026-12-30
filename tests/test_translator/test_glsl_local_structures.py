"""GLSL output declares the structures that a stage uses, wherever its function uses them."""

import subprocess

import pytest

import crosstl
from tests.conformance import toolchains

# ``Input`` is the interface of the stage, which GLSL output writes as separate variables.
SOURCES = {
    "a_branch": "if (v.uv.x > 0.5) { Input w; w.uv = 2; color = w.uv.xyx; }",
    "a_loop": "for (int i = 0; i < 2; i++) { Input w; w.uv = i; color += w.uv.xyx; }",
    "a_nested_branch": (
        "for (int i = 0; i < 2; i++) { if (i == 1) { Input w; w.uv = i; color += w.uv.xyx; } }"
    ),
}


@pytest.mark.parametrize("name", SOURCES)
def test_a_structure_of_an_inner_scope_is_declared(tmp_path, name):
    source = tmp_path / "source.hlsl"
    source.write_text("""
struct Input { float2 uv : TEXCOORD0; };
float4 PSMain(Input v) : SV_Target {
    float3 color = 1;
    %s
    return float4(color, 1);
}
""" % SOURCES[name])
    code = crosstl.translate(str(source), "opengl", format_output=False)
    assert "struct Input" in code
    glslang = toolchains.tool("glslangValidator")
    if not glslang.available:
        pytest.skip(glslang.reason)
    written = tmp_path / "written.frag"
    written.write_text(code)
    result = subprocess.run(
        [*glslang.command, "-V", str(written), "-o", str(tmp_path / "written.spv")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
