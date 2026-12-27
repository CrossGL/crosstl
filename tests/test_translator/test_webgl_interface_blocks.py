"""WebGL 2 has interface blocks for uniforms only, so its output declares the members of the others one by one."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.semantics.webgl_interface_blocks import WebGLInterfaceBlockError
from tests.conformance import runtimes
from tools.coverage import validators

STRUCTS = "struct S { vec2 a; vec3 b; };\n"
VERTEX = "#version 450\n" + STRUCTS + """
layout(location = 0) in vec2 p;
layout(location = 1) out S s;
layout(location = 4) out Data { vec2 uv; layout(location = 7) vec4 w[2]; mat3 m; flat uint id; } o;
out Named { vec2 q; flat int n; };
void main() {
    s.a = p; s.b = p.xyx * 0.25; o.uv = p * 0.5 + 0.5;
    o.w[1] = p.xyxy; o.w[0] = p.xxyy; o.m = mat3(p.x); o.m[1].z = p.y; o.id = 3u;
    q = p.yx; n = 2;
    gl_Position = vec4(p, 0, 1);
}
"""
FRAGMENT = "#version 450\n" + STRUCTS + """
layout(location = 1) in S s;
layout(location = 4) in Other { vec2 uv; layout(location = 7) vec4 w[2]; mat3 m; flat uint id; } i;
in Named { vec2 q; flat int n; } named;
layout(location = 0) out vec4 c;
vec4 f() { return i.w[1] + i.m[1].xyzz; }
void main() {
    vec2 Data_uv = i.uv;
    c = 0.1 * f() + s.b.xyzz + i.w[0] * float(i.id) + Data_uv.xyxy + named.q.xxyy * float(named.n) + s.a.xyyx;
}
"""
# Draws a triangle with each pair of shaders and prints the largest difference of the two images.
RUN = """
import json, moderngl, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
corners = context.buffer(struct.pack("6f", -1, -1, 3, -1, -1, 3))
images = []
for vertex, fragment in json.load(sys.stdin):
    program = context.program(vertex_shader=vertex, fragment_shader=fragment)
    target = context.framebuffer([context.renderbuffer((16, 16), 4, dtype="f4")])
    target.use()
    context.vertex_array(program, [(corners, "2f", "p")]).render(moderngl.TRIANGLES)
    images.append(struct.unpack("1024f", target.read(components=4, dtype="f4")))
print(json.dumps([max(abs(x - y) for x, y in zip(*images)), max(images[0]) - min(images[0])]))
"""


def translate(tmp_path, source, stage, backend="webgl"):
    path = tmp_path / f"shader.{stage}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(generated, stage):
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, stage)
        assert verdict.accepted, verdict.log


def stage_variables(generated, direction):
    pattern = rf"^(?:(?:flat|centroid) )?{direction} (\w+) (\w+)(?:\[\d\])?;"
    return {name: kind for kind, name in re.findall(pattern, generated, re.M)}


def test_both_stages_declare_the_same_variables(tmp_path):
    vertex = translate(tmp_path, VERTEX, "vert")
    fragment = translate(tmp_path, FRAGMENT, "frag")
    accepted(vertex, "vertex")
    accepted(fragment, "fragment")
    expected = {
        "cgl_location_1": "vec2",
        "cgl_location_2": "vec3",
        "cgl_location_4": "vec2",
        "cgl_location_7": "vec4",
        "cgl_location_9": "mat3",
        "cgl_location_12": "uint",
        "Named_q": "vec2",
        "Named_n": "int",
    }
    assert stage_variables(vertex, "out") == expected
    assert stage_variables(fragment, "in") == expected
    assert "flat in uint cgl_location_12;" in fragment


def test_gles_output_keeps_the_blocks(tmp_path):
    assert "} o;" in translate(tmp_path, VERTEX, "vert", "gles")


def test_an_enumeration_beside_a_structure_is_left_alone(tmp_path):
    generated = translate(
        tmp_path,
        "shader P { enum Mode { Off, On } struct In { vec2 uv @TEXCOORD0; }\n"
        "fragment { vec4 main(In input) @gl_FragColor { Mode m = Mode::On;\n"
        "return m == Mode::On ? input.uv.xyxy : vec4(0.0); } } }\n",
        "cgl",
    )
    accepted(generated, "fragment")


def test_interpolation_of_a_block_goes_to_its_members(tmp_path):
    generated = translate(
        tmp_path,
        "#version 450\nlayout(location = 2) flat in Data { uint id; vec3 q[2]; };\n"
        "layout(location = 6) centroid in More { vec2 z; } k;\nlayout(location = 0) out vec4 c;\n"
        "void main() { c = vec4(q[1], float(id)) + k.z.xyxy; }\n",
        "frag",
    )
    assert "flat in uint cgl_location_2;" in generated
    assert "flat in vec3 cgl_location_3[2];" in generated
    assert "centroid in vec2 cgl_location_6;" in generated
    accepted(generated, "fragment")


@pytest.mark.parametrize(
    ("declaration", "body", "reason"),
    [
        (
            "in D { layout(location=1) vec2 a; } d[2];",
            "c = d[1].a.xyxy;",
            "an array whose members have locations",
        ),
        (
            "struct S { vec2 a; }; vec4 g(S t) { return t.a.xyxy; } layout(location=0) in S d;",
            "c = g(d);",
            "as a whole",
        ),
        (
            "in D { vec2 a; } d;",
            "vec2 D_a = d.a * 2.0; c = D_a.xyxy;",
            "name of two variables",
        ),
    ],
)
def test_what_has_no_separate_variables_is_refused(tmp_path, declaration, body, reason):
    source = f"#version 450\n{declaration}\nlayout(location=0) out vec4 c;\nvoid main() {{ {body} }}\n"
    with pytest.raises(WebGLInterfaceBlockError, match=reason):
        translate(tmp_path, source, "frag")


def test_the_stages_link_and_draw_the_same_image(tmp_path):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    webgl = [
        translate(tmp_path, VERTEX, "vert"),
        translate(tmp_path, FRAGMENT, "frag"),
    ]
    result = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([[VERTEX, FRAGMENT], webgl]),
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "EGL_PLATFORM": "surfaceless"},
    )
    assert result.returncode == 0, result.stderr
    difference, contrast = json.loads(result.stdout)
    assert difference < 1e-4 < 0.5 < contrast
