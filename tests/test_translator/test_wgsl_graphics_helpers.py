"""GLSL graphics stages in WGSL output: projective lookups, comparison samplers, and helpers that use the stage's variables.

A helper wrote the entry point's ``input`` and ``output`` structures by name, which nothing declares in WGSL.
"""

import shutil
import subprocess

import pytest

import crosstl

LOOKUPS = """
#version 460
layout(location=0) in vec4 p;
layout(location=0) out vec4 c;
layout(binding=0) uniform sampler2D s;
layout(binding=1) uniform sampler3D v;
layout(binding=2) uniform sampler1D w;
layout(binding=3) uniform sampler2DShadow d;
vec4 at() { return p * 2.0; }
void main(){ c = textureProj(s, p) + textureProj(s, p.xyz, 1.0) + textureProjOffset(s, at(), ivec2(1)) + textureProjLod(v, p, 0.0) + textureProj(w, p.xy) + textureProjGrad(s, at().xyw, p.xy, p.yx) + textureProj(d, p); }"""
VERTEX = """
#version 450
layout(location=0) in vec4 p;
layout(location=1) in vec3 n;
layout(location=0) out vec3 vn;
layout(location=1) out vec4 vp;
uniform B { mat4 m; };
vec4 world() { return m * p; }
void pass() { vn = n * float(gl_VertexIndex); vp = world(); }
void main(){ pass(); gl_Position = world(); }"""
FRAGMENT = """
#version 450
layout(location=0) in vec4 p;
layout(location=0) out vec4 c;
layout(location=1) out vec4 e;
void at() { c = p * 2.0; e = p; }
void main(){ at(); if (p.x > 0.) return; e.x = 1.; }"""
SAMPLERS = """#include <metal_stdlib>
using namespace metal;
struct In { float4 at [[position]]; float2 uv; };
float lit(depth2d<float> map, sampler how, float2 uv) { return map.sample_compare(how, uv, 0.5); }
fragment float4 shade(In in [[stage_in]], depth2d<float> map [[texture(0)]], texture2d<float> image [[texture(1)]],
                      sampler shadow [[sampler(0)]], sampler plain [[sampler(1)]]) {
    return image.sample(plain, in.uv) * lit(map, shadow, in.uv);
}
"""


def _translate(tmp_path, source, name, target="wgsl"):
    path = tmp_path / name
    path.write_text(source.strip() + "\n")
    code = crosstl.translate(str(path), target)
    if target == "wgsl" and shutil.which("naga"):
        output = tmp_path / "out.wgsl"
        output.write_text(code)
        result = subprocess.run(["naga", output], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr + code
    return code


def test_projective_lookups_divide_the_coordinates(tmp_path):
    code = _translate(tmp_path, LOOKUPS, "lookup.frag")
    assert (
        "textureSampleBias(s, s_sampler, (input.p.xyz.xy / input.p.xyz.z), 1.0)" in code
    )
    # A coordinate that calls a function is computed once.
    assert "crossgl_divide2_vec4(at(input)), vec2<i32>(1))" in code
    assert "textureSampleLevel(v, v_sampler, (input.p.xyz / input.p.w), 0.0)" in code
    assert "(input.p.z / input.p.xyw.z)" in code


def test_sampler_that_only_compares_is_a_comparison_sampler(tmp_path):
    code = _translate(tmp_path, SAMPLERS, "shade.metal")
    assert "var shadow: sampler_comparison;" in code
    assert "how: sampler_comparison" in code
    assert "var plain: sampler;" in code


def test_helpers_receive_the_stage_structures(tmp_path):
    code = _translate(tmp_path, VERTEX, "stage.vert")
    assert "(*cgl_output).vp = world(cgl_input_1);" in code
    assert "pass_(cgl_VertexIndex, input, &output);" in code
    code = _translate(tmp_path, FRAGMENT, "stage.frag")
    assert "at(input, &output);" in code


@pytest.mark.parametrize("target, call", [("directx", "pass("), ("rust", "pass(")])
def test_helper_reads_the_vulkan_vertex_index(tmp_path, target, call):
    code = _translate(tmp_path, VERTEX, "stage.vert", target)
    assert call + "cgl_VertexIndex, " in code
    assert "gl_VertexIndex)" not in code.replace("cgl_VertexIndex", "")


def test_rust_helper_writes_the_stage_output(tmp_path):
    code = _translate(tmp_path, FRAGMENT, "stage.frag", "rust")
    assert "at(&mut output, input);" in code
