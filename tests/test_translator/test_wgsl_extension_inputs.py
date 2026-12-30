"""Barycentric weights, per-vertex values and the draw index in WGSL, with the extensions of wgpu."""

import pytest

import crosstl
from tools.coverage import validators

ATTRIBUTES = """struct I { nointerpolation float2 a : TEXCOORD0; float4 p : SV_Position; };
float4 main(I i, nointerpolation float3 c : COLOR0, float3 b : SV_Barycentrics) : SV_Target {
    uint k = 2u;
    float2 r = GetAttributeAtVertex(i.a, 1u) + i.a;
    return float4(b.x * GetAttributeAtVertex(c, 0) + b.y * GetAttributeAtVertex(c, k), r.x + i.p.x);
}"""
GLSL = """#version 460
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec3 c[];
layout(location = 0) out vec4 color;
void main() { color = vec4(%s, 1.0); }"""


def _translate(tmp_path, source, suffix, target="wgsl", stage="fragment"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    target = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
    if validators.available(target):
        verdict = validators.validate(target, code, stage)
        assert verdict.accepted, verdict.log + code
    return code


def test_barycentric_weights_and_per_vertex_arrays(tmp_path):
    source = GLSL % "gl_BaryCoordEXT.x * c[0] + gl_BaryCoordEXT.y * c[1]"
    code = _translate(tmp_path, source, ".frag")
    assert code.count("enable wgpu_per_vertex;") == 1
    assert "@builtin(barycentric) " in code
    assert "@location(0) @interpolate(per_vertex) c: array<vec3<f32>, 3>" in code


def test_linear_weights(tmp_path):
    code = _translate(tmp_path, GLSL % "gl_BaryCoordNoPerspEXT * c[2]", ".frag")
    assert "@builtin(barycentric_no_perspective)" in code


def test_both_kinds_of_weights(tmp_path):
    """WGSL gives a shader one of the two kinds, and the linear weights follow from the other."""
    source = GLSL % "gl_BaryCoordEXT + gl_BaryCoordNoPerspEXT"
    code = _translate(tmp_path, source, ".frag")
    assert "@builtin(barycentric)" in code
    assert "barycentric_no_perspective" not in code
    assert "crossgl_linear_barycentrics(" in code


@pytest.mark.parametrize("target", ["wgsl", "opengl", "vulkan"])
def test_get_attribute_at_vertex_reads_an_array(tmp_path, target):
    """A plain read of such an input is the value of the first vertex, as in Direct3D."""
    code = _translate(tmp_path, ATTRIBUTES, ".frag.hlsl", target)
    assert "GetAttributeAtVertex" not in code
    if target == "wgsl":
        assert "(i.a[1u] + i.a[0])" in code
        assert "c[k]" in code


def test_draw_index(tmp_path):
    source = "#version 460\nvoid main() { gl_Position = vec4(gl_DrawID); }"
    code = _translate(tmp_path, source, ".vert", stage="vertex")
    assert "enable draw_index;" in code
    assert "@builtin(draw_index) draw_index: u32" in code
    assert "i32(draw_index)" in code
