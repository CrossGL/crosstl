"""WebGL 2 output writes texture gathers as single samples and arrays of arrays as arrays of structures."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.codegen.glsl_refusals import WebGLLoweringRefused
from tests.conformance import runtimes
from tools.coverage import validators

HEAD = (
    "#version 450\nlayout(location = 0) in vec4 u;\nlayout(location = 0) out vec4 c;\n"
)
GATHERS = HEAD + """
layout(binding = 0) uniform sampler2D s;
layout(binding = 1) uniform isampler2D k;
layout(binding = 2) uniform sampler2DArray a;
void main() {
    c = textureGather(s, u.xy) + textureGather(s, u.xy, 2) + vec4(textureGather(k, u.xy, 1));
    c += textureGather(a, u.xyz) + textureGatherOffset(s, u.xy, ivec2(1, -2));
    c += textureGatherOffsets(s, u.xy, ivec2[4](ivec2(0), ivec2(1, 0), ivec2(2, 3), ivec2(-3)), 1);
}
"""
COMPARISONS = HEAD + """
layout(binding = 3) uniform sampler2DShadow d;
void main() {
    c = textureGather(d, u.xy, u.w) + 0.25 * textureGatherOffset(d, u.xy, 0.3, ivec2(1, -1));
}
"""
CUBES = HEAD + """
layout(binding = 4) uniform samplerCube e;
layout(binding = 5) uniform isamplerCube j;
layout(binding = 0) uniform samplerCubeShadow q;
void main() {
    // Every direction, a little off the corners of the cube, beyond which there is no texel to gather.
    float turn = 6.2831853 * u.x;
    vec3 way = vec3(cos(turn) * cos(3.1415927 * (u.y - 0.5)), sin(3.1415927 * (u.y - 0.5)), sin(turn) * cos(3.1415927 * (u.y - 0.5)));
    vec3 a = abs(way) / max(abs(way.x), max(abs(way.y), abs(way.z)));
    if (min(a.x, min(a.y, a.z)) > 0.75) way = vec3(1.0, 0.1, 0.2);
    c = textureGather(e, way) + 2.0 * textureGather(e, way * 3.0, 1);
    c += 4.0 * vec4(textureGather(j, way, 2)) + 8.0 * textureGather(q, way, 0.5);
}
"""
ARRAYS = HEAD + """
const int N = 2;
const float K[N][3] = float[N][3](float[3](1, 2, 3), float[3](4, 5, 6));
struct T { vec2 z[2][N][2]; float w; };
layout(std140, binding = 0) uniform U { float before; float m[2][3]; mat3 r[2][2]; T ts[2]; float after; };
float[2][3] g(float x) { float r[2][3]; r[0] = float[3](x, x, x); r[1] = K[1]; return r; }
void h(inout float q[2][3], out float p[3]) { q[1][0] += 1.0; p = q[0]; }
void main() {
    int i = int(u.x);
    float a[2][3] = g(u.y);
    float b[3];
    h(a, b);
    h(a, a[1]);
    T t = ts[1];
    vec2 zz[2][2] = t.z[i];
    float n = float(a.length() + a[0].length());
    bool e = a == m;
    float s[2][3] = {{1, 2, 3}, {4, 5, 6}};
    float v[2][3];
    v = float[2][3](b, s[i]);
    for (int k = 0; k < 2; k++) for (int j = 0; j < 3; ++j) n += s[k][j] * K[k][j] + v[k][j];
    c = vec4(n, b[2], zz[1][i].x + g(1.0)[1][2], e ? after : (r[i][1] * u.xyz).x) + (u.x > 0.5 ? a[1] : b)[1];
}
"""
HLSL = """
struct P { float w; float2 g[2][2]; };
cbuffer C { float k[2][3]; float tail; };
ConstantBuffer<P> block;
Texture2D<float4> t; Texture2D<float> d; SamplerState s; SamplerComparisonState cmp;
float4 main(float4 u : TEXCOORD0) : SV_Target {
    int i = (int)u.x;
    P p = {1.0, {{float2(1, 2), u.xy}, {u.yy, u.zw}}};
    float z[2][3] = (float[2][3])0;
    z[i][1] += 2;
    return t.GatherGreen(s, u.xy) + d.GatherCmp(cmp, u.xy, u.z) + k[i][2] + tail + z[0][1] + block.g[i][1].x + p.g[1][i].y;
}
"""
# Draws with two fragment shaders, desktop and WebGL, and prints the largest difference of their colours.
RUN = """
import json, moderngl, random, struct, sys
shaders, lo, hi = json.load(sys.stdin)
context = moderngl.create_standalone_context(require=430, backend="egl")
number = random.Random(7)
floats = lambda count: struct.pack(f"{count}f", *(number.random() for _ in range(count)))
smooth = context.texture((7, 5), 4, floats(140), dtype="f4")
smooth.repeat_x = False
whole = context.texture((6, 6), 4, struct.pack("144i", *(number.randrange(-50, 50) for _ in range(144))), dtype="i4")
whole.filter = (moderngl.NEAREST, moderngl.NEAREST)
layers = context.texture_array((4, 4, 3), 4, floats(192), dtype="f4")
depth = context.depth_texture((8, 8), floats(64))
depth.compare_func = "<="
cube = context.texture_cube((5, 5), 4, floats(600), dtype="f4")
faces = context.texture_cube((4, 4), 4, struct.pack("384i", *range(384)), dtype="i4")
faces.filter = (moderngl.NEAREST, moderngl.NEAREST)
shadow = context.depth_texture_cube((6, 6), floats(216))
shadow.compare_func = "<="
# moderngl does not set the unit of a samplerCubeShadow, so that one stays on the first unit.
units = {"q": 0, "k": 1, "a": 2, "d": 3, "e": 4, "j": 5, "s": 6}
for unit, texture in enumerate((shadow, whole, layers, depth, cube, faces, smooth)):
    texture.use(unit)
block = context.buffer(struct.pack("400f", *range(400)))
block.bind_to_uniform_block(0)
VERTEX = '''
uniform vec4 lo, hi;
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    cgl_location_0 = vec4(mix(lo.xy, hi.xy, p * 0.5 + 0.5), lo.zw);
}
'''
HEADS = (
    "#version 450\\nlayout(location = 0) out vec4 cgl_location_0;",
    "#version 300 es\\nprecision highp float;\\nout vec4 cgl_location_0;",
)
images = []
for head, fragment in zip(HEADS, shaders):
    program = context.program(vertex_shader=head + VERTEX, fragment_shader=fragment)
    program["lo"], program["hi"] = lo, hi
    for name in program:
        member = program[name]
        if isinstance(member, moderngl.UniformBlock):
            member.binding = 0
        elif name in units:
            member.value = units[name]
    target = context.framebuffer([context.renderbuffer((32, 32), 4, dtype="f4")])
    target.use()
    context.vertex_array(program, []).render(moderngl.TRIANGLES, 3)
    images.append(struct.unpack("4096f", target.read(components=4, dtype="f4")))
print(json.dumps([max(abs(x - y) for x, y in zip(*images)), min(images[0]), max(images[0])]))
"""


def translate(tmp_path, source, name="shader.frag", backend="webgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(generated):
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("gathers.frag", GATHERS),
        ("comparisons.frag", COMPARISONS),
        ("cubes.frag", CUBES),
        ("arrays.frag", ARRAYS),
        ("shader.hlsl", HLSL),
    ],
)
def test_webgl_output_has_neither(tmp_path, name, source):
    generated = translate(tmp_path, source, name)
    assert "textureGather" not in generated
    assert not re.search(r"\b(float|vec2|mat3)( \w+)?\[\w+\]\[\w+\]", generated)
    accepted(generated)


@pytest.mark.parametrize("source", [GATHERS, ARRAYS])
def test_gles_output_keeps_both(tmp_path, source):
    generated = translate(tmp_path, source, backend="gles")
    assert "cgl_gather" not in generated
    assert "cgl_array" not in generated


@pytest.mark.parametrize(
    ("source", "lo", "hi"),
    [
        (GATHERS, (-0.3, -0.3, 1.0, 0.5), (1.4, 1.3, 0.0, 0.0)),
        (COMPARISONS, (-0.3, -0.3, 1.0, 0.5), (1.4, 1.3, 0.0, 0.0)),
        (CUBES, (0.0, 0.0, 1.0, 0.5), (1.0, 1.0, 0.0, 0.0)),
        (ARRAYS, (0.0, 0.0, 1.0, 0.5), (1.99, 1.0, 0.0, 0.0)),
    ],
)
def test_webgl_output_draws_what_the_source_does(tmp_path, source, lo, hi):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    shaders = (source, translate(tmp_path, source))
    run = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps((shaders, lo, hi)),
        capture_output=True,
        text=True,
        env={**os.environ, "EGL_PLATFORM": "surfaceless"},
    )
    assert run.returncode == 0, run.stderr
    difference, least, most = json.loads(run.stdout)
    assert difference < 1e-4
    assert most > least


def test_names_of_the_program_are_not_taken(tmp_path):
    source = HEAD + (
        "struct cgl_array_float_3 { int k; };\nfloat cgl_gather_x = 1.0;\nuniform sampler2D s;\n"
        "void main() { cgl_array_float_3 z; z.k = 1; float a[2][3]; a[1][2] = u.x;\n"
        "c = textureGather(s, u.xy) * cgl_gather_x + a[1][2] + float(z.k); }\n"
    )
    generated = translate(tmp_path, source)
    assert "cgl_array_float_3_2 a[2];" in generated
    assert "cgl_gather_x_2(s, " in generated
    accepted(generated)


@pytest.mark.parametrize(
    "body",
    [
        "uniform samplerCubeArray s; void main() { c = textureGather(s, u); }",
        "uniform sampler2D s[2][2]; void main() { c = texture(s[1][0], u.xy); }",
        "vec4 last(float w[2][3]) { return vec4(w[1][2]); }"
        "layout(location = 1) in float v[2][3]; void main() { c = last(v); }",
    ],
)
def test_what_has_no_such_form_is_refused(tmp_path, body):
    with pytest.raises(WebGLLoweringRefused):
        translate(tmp_path, HEAD + body)
