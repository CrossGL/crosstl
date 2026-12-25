"""Samples with a lowest level of detail are limited by a function in GLSL ES, WebGL and desktop GLSL output."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.codegen.texture_lod_clamp import TextureLodClampUnsupportedError
from tests.conformance import runtimes
from tools.coverage import validators

HLSL = """
Texture2D<float4> t; Texture2DArray<float4> a; TextureCube<float4> c; Texture3D<float4> v; Texture2D<int4> n;
Texture2D<float> d; SamplerState s; SamplerComparisonState cmp;
float4 main(float4 u : TEXCOORD0, float k : TEXCOORD1) : SV_Target {
    float4 r = t.Sample(s, u.xy, int2(0, 0), k) + t.Sample(s, u.xy, int2(1, -2), k);
    r += t.SampleBias(s, u.xy, 0.5, int2(0, 0), k) + a.Sample(s, u.xyz, int2(0, 0), k);
    r += c.Sample(s, u.xyz, k) + v.Sample(s, u.xyz, int3(0, 1, 0), k);
    r += t.SampleGrad(s, u.xy, u.zw, u.wz, int2(0, 0), k) + c.SampleGrad(s, u.xyz, u.xyz, u.zyx, k);
    r += n.Sample(s, u.xy, int2(0, 0), k);
    return r + d.SampleCmp(cmp, u.xy, u.z, int2(0, 0), k);
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
struct I { float4 p [[position]]; float4 uv; };
fragment float4 f(I i [[stage_in]], texture2d<float> t [[texture(0)]], texturecube<float> c [[texture(1)]],
                  sampler s [[sampler(0)]]) {
    return t.sample(s, i.uv.xy, min_lod_clamp(i.uv.w)) + c.sample(s, i.uv.xyz, bias(1.0), min_lod_clamp(2.0));
}
"""
CROSSGL = """
shader Levels {
    sampler2D s; samplerCube k; sampler3D v; sampler2DArray a;
    struct FSInput { vec4 p @location(0); };
    fragment {
        vec4 main(FSInput i) @gl_FragColor {
            vec4 p = i.p;
            return vec4(
                textureClamp(s, p.xy, 1.5, 0.5).x + textureGradClamp(s, p.xy, p.zw, p.wz, 2.0).y,
                textureClamp(k, p.xyz, 2.25).x + textureGradClamp(k, p.xyz, p.yzw, p.zwx, 1.0).y,
                textureClamp(v, p.xyz, p.w).x, textureClamp(a, vec3(p.yz, 1.0), 0.75).x);
        }
    }
}
"""
# The same values from desktop OpenGL's own queries; a cube map's gradients are those of its place, which are linear.
DESKTOP = """#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out vec4 c;
layout(binding = 0) uniform sampler2D s;
layout(binding = 1) uniform samplerCube k;
layout(binding = 2) uniform sampler3D v;
layout(binding = 3) uniform sampler2DArray a;
float flat_level(vec2 x, vec2 y) { return log2(max(length(x * vec2(64, 32)), length(y * vec2(64, 32)))); }
float face_level(vec3 q, vec3 x, vec3 y) {
    vec3 m = abs(q);
    if (m.x >= m.y && m.x >= m.z) { q = q.yzx; x = x.yzx; y = y.yzx; }
    else if (m.y >= m.z) { q = q.xzy; x = x.xzy; y = y.xzy; }
    vec2 g = (x.xy * q.z - q.xy * x.z) / (q.z * q.z), h = (y.xy * q.z - q.xy * y.z) / (q.z * q.z);
    return log2(16.0 * max(length(g), length(h)));
}
void main() {
    c.x = textureLod(s, p.xy, max(textureQueryLod(s, p.xy).y + 0.5, 1.5)).x;
    c.x += textureLod(s, p.xy, max(flat_level(p.zw, p.wz), 2.0)).y;
    c.y = textureLod(k, p.xyz, max(textureQueryLod(k, p.xyz).y, 2.25)).x;
    c.y += textureLod(k, p.xyz, max(face_level(p.xyz, p.yzw, p.zwx), 1.0)).y;
    c.z = textureLod(v, p.xyz, max(textureQueryLod(v, p.xyz).y, p.w)).x;
    c.w = textureLod(a, vec3(p.yz, 1.0), max(textureQueryLod(a, p.yz).y, 0.75)).x;
}
"""
# Draws with both fragment shaders and prints the largest difference of their colours and how many colours there are.
RUN = """
import json, moderngl, random, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
number = random.Random(3)
noise = lambda texels: struct.pack(f"{4 * texels}f", *(number.random() for _ in range(4 * texels)))
# llvmpipe 25.2 answers textureQueryLod wrongly for a cube map of floats, so that one holds bytes.
textures = (
    context.texture((64, 32), 4, noise(2048), dtype="f4"), context.texture_cube((32, 32), 4, number.randbytes(24576)),
    context.texture3d((16, 8, 32), 4, noise(4096), dtype="f4"),
    context.texture_array((16, 64, 3), 4, noise(3072), dtype="f4"),
)
for unit, texture in enumerate(textures):
    texture.build_mipmaps()
    texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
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
shaders = json.load(sys.stdin)
worst, seen = 0.0, set()
programs = [
    context.program(vertex_shader=HEADS["300 es" in fragment] + VERTEX, fragment_shader=fragment)
    for fragment in shaders
]
for draw in range(8):
    scale = 2.0 ** (draw - 5)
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
    if validators.available(backend):
        verdict = validators.validate(backend, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["gles", "webgl"])
@pytest.mark.parametrize(
    ("name", "source"), [("s.hlsl", HLSL), ("s.metal", METAL), ("s.cgl", CROSSGL)]
)
def test_clamped_samples_are_written_as_functions(tmp_path, backend, name, source):
    generated = translate(tmp_path, source, name, backend)
    assert "ClampARB" not in generated
    assert not re.search(r"\btexture\w*Clamp\(", generated)
    assert "max(level, least)" in generated
    accepted(backend, generated)


@pytest.mark.parametrize("backend", ["webgl", "opengl"])
def test_clamped_samples_read_the_limited_level(tmp_path, backend):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    shaders = (DESKTOP, translate(tmp_path, CROSSGL, "s.cgl", backend))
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
    assert seen > 500


@pytest.mark.parametrize("backend", ["gles", "webgl"])
@pytest.mark.parametrize(
    ("sample", "reason"),
    [
        ("textureOffsetClamp(s, i.p.xy, ivec2(i.p.zw), 1.0)", "constants"),
        ("vec4(textureCompareClamp(q, i.p.xyz, i.p.w, 1.0))", "2D texture"),
    ],
)
def test_what_has_no_such_form_is_refused(tmp_path, backend, sample, reason):
    source = (
        "shader S { sampler2D s; samplerCubeShadow q; struct I { vec4 p @location(0); };\n"
        "fragment { vec4 main(I i) @gl_FragColor { return " + sample + "; } } }"
    )
    with pytest.raises(TextureLodClampUnsupportedError, match=reason):
        translate(tmp_path, source, "s.cgl", backend)


EXTENSION = "GL_ARB_sparse_texture_clamp"
PLAIN = f"#version 450 core\n#extension {EXTENSION} : require\n"


@pytest.mark.parametrize(("name", "source"), [("s.metal", METAL), ("s.cgl", CROSSGL)])
def test_desktop_output_defines_the_functions_a_driver_lacks(tmp_path, name, source):
    generated = translate(tmp_path, source, name, "opengl")
    assert PLAIN not in generated
    assert (
        f"#ifdef {EXTENSION}\n#extension {EXTENSION} : require\n#endif\n" in generated
    )
    accepted("glsl", generated)
    # glslang has the extension. Under another name it compiles the functions.
    missing = generated.replace(EXTENSION, "GL_missing").replace("ClampARB", "Missing")
    accepted("glsl", missing)


def test_a_vertex_shader_of_the_same_file_has_no_derivatives(tmp_path):
    source = METAL.replace("struct I {", "struct I { float w;") + (
        "vertex I v(uint i [[vertex_id]]) { I o; o.p = o.uv = float4(i); o.w = 1; return o; }\n"
    )
    generated = translate(tmp_path, source, "s.metal", "opengl")
    assert f"#ifndef {EXTENSION}\n#ifdef GL_FRAGMENT_SHADER\nvec4 texture" in generated
    missing = generated.replace(EXTENSION, "GL_missing").replace("ClampARB", "Missing")
    if validators.available("glsl"):
        for stage in ("vertex", "fragment"):
            verdict = validators.validate("glsl", missing, stage)
            assert verdict.accepted, verdict.log


def test_an_offset_needs_the_extension(tmp_path):
    source = CROSSGL.replace(
        "textureClamp(s, p.xy, 1.5, 0.5)",
        "textureOffsetClamp(s, p.xy, ivec2(1, 2), 1.5, 0.5)",
    )
    generated = translate(tmp_path, source, "s.cgl", "opengl")
    assert generated.startswith(PLAIN)
