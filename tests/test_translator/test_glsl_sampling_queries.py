"""Depth comparisons with a level-of-detail bias, unlimited level queries and sample counts in GLSL, GLSL ES and WebGL."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from tests.conformance import runtimes
from tools.coverage import validators

BIASED = """
Texture1D t1; Texture1DArray t1a; Texture2D t2; Texture2DArray t2a; TextureCube tc;
SamplerComparisonState s;
float4 main(float4 p : TEXCOORD0, float b : TEXCOORD1) : SV_Target {
    float r = t2.SampleCmpBias(s, p.xy, p.z, b) + t2.SampleCmpBias(s, p.xy, p.z, b, int2(1, -2));
    r += tc.SampleCmpBias(s, p.xyz, p.w, b) + t1.SampleCmpBias(s, p.x, p.z, b);
    r += t1a.SampleCmpBias(s, p.xy, p.z, b) + t2a.SampleCmpBias(s, p.xyz, p.w, b, int2(1, 1));
    return r + t2a.SampleCmpBias(s, p.xyz, p.w, 0.5);
}
"""
METAL_BIASED = """
#include <metal_stdlib>
using namespace metal;
struct I { float4 p [[position]]; float4 uv; };
fragment float4 f(I i [[stage_in]], depth2d<float> d [[texture(0)]], depth2d_array<float> a [[texture(1)]],
                  depthcube<float> c [[texture(2)]], sampler s [[sampler(0)]]) {
    float r = d.sample_compare(s, i.uv.xy, i.uv.z, bias(i.uv.w));
    r += d.sample_compare(s, i.uv.xy, i.uv.z, bias(0.5), int2(1, 1));
    r += a.sample_compare(s, i.uv.xy, 1, i.uv.z, bias(i.uv.w));
    return r + c.sample_compare(s, i.uv.xyz, i.uv.w, bias(0.25));
}
"""
METAL_LEVELS = """
#include <metal_stdlib>
using namespace metal;
struct I { float4 p [[position]]; float4 uv; };
fragment float4 f(I i [[stage_in]], depth2d<float> d [[texture(0)]], texture2d_array<float> a [[texture(1)]],
                  texturecube<float> c [[texture(2)]], texture3d<float> v [[texture(3)]], sampler s [[sampler(0)]]) {
    return float4(d.calculate_unclamped_lod(s, i.uv.xy), a.calculate_unclamped_lod(s, i.uv.xy),
                  c.calculate_unclamped_lod(s, i.uv.xyz), v.calculate_unclamped_lod(s, i.uv.xyz));
}
"""
GLSL_LEVELS = """#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out vec4 c;
layout(binding = 0) uniform sampler2D s;
layout(binding = 1) uniform samplerCube k;
layout(binding = 2) uniform sampler3D v;
layout(binding = 3) uniform sampler2DArray a;
void main() {
    c = vec4(textureQueryLod(s, p.xy).y, textureQueryLod(k, p.xyz).y, textureQueryLod(v, p.xyz).y, textureQueryLod(a, p.yz).y);
}
"""
HLSL_COUNT = """
uint count() { return GetRenderTargetSampleCount(); }
float4 main(float4 p : TEXCOORD0) : SV_Target { return p / GetRenderTargetSampleCount() + count(); }
"""
METAL_COUNT = """
#include <metal_stdlib>
using namespace metal;
fragment float4 f(float4 p [[position]]) { return p / float(get_num_samples()); }
"""
# Draws with two fragment shaders, desktop and WebGL, and prints the largest difference of their colours.
RUN = """
import json, moderngl, random, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
textures = (
    context.texture((64, 32), 4), context.texture_cube((32, 32), 4), context.texture3d((16, 8, 32), 4),
    context.texture_array((16, 64, 3), 4),
)
for unit, texture in enumerate(textures):
    texture.build_mipmaps()
    texture.use(unit)
VERTEX = '''
uniform mat4 m;
void main() {
    gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
    cgl_location_0 = m * gl_Position;
}
'''
HEADS = (
    "#version 450\\nlayout(location = 0) out vec4 cgl_location_0;",
    "#version 300 es\\nprecision highp float;\\nout vec4 cgl_location_0;",
)
number = random.Random(7)
worst, seen = 0.0, set()
programs = [
    context.program(vertex_shader=head + VERTEX, fragment_shader=fragment)
    for head, fragment in zip(HEADS, json.load(sys.stdin))
]
for draw in range(6):
    scale = 2.0 ** number.randint(-3, 3)
    matrix = struct.pack("16f", *(scale * number.uniform(-1, 1) for _ in range(16)))
    images = []
    for program in programs:
        program["m"].write(matrix)
        for unit, name in enumerate("skva"):
            program[name].value = unit
        target = context.framebuffer([context.renderbuffer((16, 16), 4, dtype="f4")])
        target.use()
        context.vertex_array(program, []).render(moderngl.TRIANGLES, 3)
        images.append(struct.unpack("1024f", target.read(components=4, dtype="f4")))
    worst = max(worst, *(abs(x - y) for x, y in zip(*images)))
    seen.update(images[0])
print(json.dumps([worst, len(seen)]))
"""


def translate(tmp_path, source, name, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(backend, generated):
    language = {"opengl": "glsl"}.get(backend, backend)
    if validators.available(language):
        verdict = validators.validate(language, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["opengl", "gles", "webgl"])
@pytest.mark.parametrize(
    ("name", "source"), [("s.hlsl", BIASED), ("s.metal", METAL_BIASED)]
)
def test_comparisons_keep_their_bias(tmp_path, name, source, backend):
    generated = translate(tmp_path, source, name, backend)
    if name == "s.hlsl":
        assert "texture(t2, vec3(p.xy, p.z), b)" in generated
        assert "textureOffset(t2, vec3(p.xy, p.z), ivec2(1, (-2)), b)" in generated
        assert "texture(tc, vec4(p.xyz, p.w), b)" in generated
    arrays = "GL_EXT_texture_shadow_lod" in generated
    assert arrays == (backend != "webgl")
    assert ("textureGrad(" in generated) == (backend == "webgl")
    accepted(backend, generated)


def test_a_webgl_array_comparison_scales_its_gradients(tmp_path):
    generated = translate(tmp_path, BIASED, "s.hlsl", "webgl")
    assert (
        "textureGrad(t2a, vec4(p.xyz, p.w), dFdx((p.xyz).xy) * exp2(0.5), dFdy((p.xyz).xy) * exp2(0.5))"
        in generated
    )


def test_a_webgl_array_comparison_evaluates_its_place_once(tmp_path):
    source = """
    Texture2DArray t; SamplerComparisonState s; static float n = 0;
    float3 next(float2 p) { n += 1; return float3(p, n); }
    float4 main(float4 p : TEXCOORD0) : SV_Target { return t.SampleCmpBias(s, next(p.xy), p.z, p.w) + n; }
    """
    with pytest.raises(Exception, match="GL_EXT_texture_shadow_lod"):
        translate(tmp_path, source, "s.hlsl", "webgl")
    accepted("opengl", translate(tmp_path, source, "s.hlsl", "opengl"))


def test_a_clamped_comparison_has_a_bias_only_where_glsl_has_one(tmp_path):
    source = """
    Texture2D t; Texture2DArray a; SamplerComparisonState s;
    float4 main(float4 p : TEXCOORD0) : SV_Target {{ return {}.SampleCmpBias(s, {}, p.z, p.w, int2(1, 2), 0.5); }}
    """
    generated = translate(tmp_path, source.format("t", "p.xy"), "s.hlsl", "opengl")
    assert "textureOffsetClampARB(t, vec3(p.xy, p.z), ivec2(1, 2), 0.5, p.w)" in (
        generated
    )
    with pytest.raises(Exception, match="compares sampler2DArrayShadow without"):
        translate(tmp_path, source.format("a", "p.xyz"), "s.hlsl", "opengl")


def test_metal_keeps_its_bias_and_its_level_queries(tmp_path):
    generated = translate(tmp_path, METAL_BIASED, "s.metal", "metal")
    assert "d.sample_compare(s, i.uv.xy, i.uv.z, bias(i.uv.w))" in generated
    assert "d.sample_compare(s, i.uv.xy, i.uv.z, bias(0.5), int2(1, 1))" in generated
    assert "c.sample_compare(s, i.uv.xyz, i.uv.w, bias(0.25))" in generated
    generated = translate(tmp_path, METAL_LEVELS, "s.metal", "metal")
    assert "d.calculate_unclamped_lod(s, i.uv.xy)," in generated
    assert "calculate_clamped_lod" not in generated


def test_a_metal_clamp_follows_the_bias(tmp_path):
    source = METAL_BIASED.replace("bias(0.5)", "bias(0.5), min_lod_clamp(2.0)")
    generated = translate(tmp_path, source, "s.metal", "metal")
    assert "bias(0.5), min_lod_clamp(2.0), int2(1, 1))" in generated
    generated = translate(tmp_path, METAL_BIASED, "s.metal", "directx")
    assert "d.SampleCmpBias(s, i.uv.xy, i.uv.z, 0.5, int2(1, 1))" in generated


@pytest.mark.parametrize("backend", ["opengl", "gles", "webgl"])
def test_unlimited_levels_come_from_the_derivatives(tmp_path, backend):
    generated = translate(tmp_path, METAL_LEVELS, "s.metal", backend)
    assert ("textureQueryLod" in generated) == (backend == "opengl")
    assert ("cgl_query_level_cube(" in generated) == (backend != "opengl")
    accepted(backend, generated)


@pytest.mark.parametrize("backend", ["gles", "webgl"])
@pytest.mark.parametrize(
    "read", ["textureQueryLod(s, p.xy).x", "float(textureQueryLod(s, p.xy))"]
)
def test_a_limited_level_needs_the_number_of_levels(tmp_path, backend, read):
    source = GLSL_LEVELS.replace("textureQueryLod(s, p.xy).y", read)
    with pytest.raises(Exception, match="textureQueryLod"):
        translate(tmp_path, source, "s.frag", backend)


def test_names_of_the_program_are_not_taken(tmp_path):
    source = GLSL_LEVELS.replace(
        "void main() {", "float cgl_query_level = 2.0;\nvoid main() {"
    ).replace("(s, p.xy).y", "(s, p.xy).y * cgl_query_level")
    generated = translate(tmp_path, source, "s.frag", "webgl")
    assert ", vec2(textureSize(s, 0)))" in generated
    assert "cgl_query_level_2(" in generated
    accepted("webgl", generated)


def test_computed_levels_are_the_queried_ones(tmp_path):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    shaders = (GLSL_LEVELS, translate(tmp_path, GLSL_LEVELS, "s.frag", "webgl"))
    run = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps(shaders),
        capture_output=True,
        text=True,
        env={**os.environ, "EGL_PLATFORM": "surfaceless"},
    )
    assert run.returncode == 0, run.stderr
    worst, seen = json.loads(run.stdout)
    assert worst < 1e-2
    assert seen > 100


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize(
    ("name", "source"), [("s.hlsl", HLSL_COUNT), ("s.metal", METAL_COUNT)]
)
def test_the_sample_count_is_a_variable(tmp_path, name, source, backend):
    generated = translate(tmp_path, source, name, backend)
    assert "/ float(uint(gl_NumSamples))" in generated
    accepted(backend, generated)


def test_the_sample_count_changes_its_function(tmp_path):
    assert "get_num_samples()" in translate(tmp_path, HLSL_COUNT, "s.hlsl", "metal")
    generated = translate(tmp_path, METAL_COUNT, "s.metal", "directx")
    assert "GetRenderTargetSampleCount()" in generated
    generated = translate(tmp_path, HLSL_COUNT, "s.hlsl", "directx")
    assert not re.search(r"\w\(GetRenderTargetSampleCount", generated)


def test_a_function_of_the_program_is_called(tmp_path):
    source = METAL_COUNT.replace(
        "fragment", "static int get_num_samples() { return 3; }\nfragment"
    )
    generated = translate(tmp_path, source, "s.metal", "opengl")
    assert "gl_NumSamples" not in generated
