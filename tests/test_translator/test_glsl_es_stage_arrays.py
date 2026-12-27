"""GLSL ES and WebGL output of stage arrays of arrays, of a second blend colour and of early fragment tests."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.conformance import runtimes
from tools.coverage import validators

PAIR = """
struct V { float4 p : SV_Position; float4 a[2][3] : TEXCOORD0; float2 b[2][2] : B; };
V VSMain(float2 at : POSITION) {
    V v;
    v.p = float4(at, 0.0, 1.0);
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 3; j++) v.a[i][j] = float4(at, i, j) * (1.0 + i * 3 + j);
        for (int k = 0; k < 2; k++) v.b[i][k] = at.yx * (i - 2.0 * k);
    }
    return v;
}
float4 PSMain(V v) : SV_Target {
    int i = int(v.p.x) & 1;
    float4 row[3] = v.a[1 - i];
    return v.a[i][(int(v.p.y) & 3) % 3] + 0.5 * row[2] + float4(v.b[1][i], v.b[i][0]) + v.a[1][2][i];
}
"""
RUN = """
import json, moderngl, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
corners = context.buffer(struct.pack("6f", -1.0, -1.0, 3.0, -1.0, -1.0, 3.0))
images = []
for text in json.load(sys.stdin):
    version, rest = text.split("\\n", 1)
    # The host defines GL_VERTEX_SHADER or GL_FRAGMENT_SHADER for the stage it compiles, a name Mesa reserves.
    rest = rest.replace("ifdef GL_", "ifdef HOST_")
    vertex, fragment = (f"{version}\\n#define HOST_{stage}_SHADER 1\\n{rest}" for stage in ("VERTEX", "FRAGMENT"))
    program = context.program(vertex_shader=vertex, fragment_shader=fragment)
    target = context.framebuffer([context.renderbuffer((16, 16), 4, dtype="f4")])
    target.use()
    position = next(name for name in program if isinstance(program[name], moderngl.Attribute))
    context.vertex_array(program, [(corners, "2f", position)]).render(moderngl.TRIANGLES)
    images.append(struct.unpack("1024f", target.read(components=4, dtype="f4")))
worst = max(abs(x - y) for image in images for x, y in zip(images[0], image))
print(json.dumps([worst, len(set(images[0]))]))
"""


def translate(tmp_path, name, source, backend):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def accepted(backend, generated):
    if validators.available(backend):
        verdict = validators.validate(backend, generated, "fragment")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_stage_arrays_of_arrays_have_one_length(tmp_path, backend):
    source = """#version 450
layout(location = 0) in vec4 a[2][3];
layout(location = 0) out vec4 c;
void main() { c = a[1][2] + a[0][int(a[1][0].x)] + vec4(a[1][1][2]); }
"""
    generated = translate(tmp_path, "a.frag", source, backend)
    name = re.search(r"\bin vec4 (\w+)\[6\];", generated)[1]
    assert f"{name}[5] + {name}[int(int({name}[3].x))]" in generated
    assert f"{name}[4][2]" in generated
    accepted(backend, generated)
    assert "a[2][3]" in translate(tmp_path, "a.frag", source, "opengl")


def test_stage_arrays_keep_their_values(tmp_path):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    texts = [
        translate(tmp_path, "pair.hlsl", PAIR, backend)
        for backend in ("opengl", "gles", "webgl")
    ]
    run = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        env={**os.environ, "EGL_PLATFORM": "surfaceless"},
    )
    assert run.returncode == 0, run.stderr
    worst, seen = json.loads(run.stdout)
    assert worst < 1e-4
    assert seen > 200


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_a_written_row_is_refused(tmp_path, backend):
    source = """#version 450
layout(location = 0) in vec4 p;
layout(location = 0) out vec4 a[2][3];
void main() { vec4 row[3] = vec4[3](p, p, p); a[0] = row; a[1] = row; gl_Position = p; }
"""
    with pytest.raises(TranslationDiagnostic, match="(?i)array.* of arrays"):
        translate(tmp_path, "row.vert", source, backend)


SECOND_COLOUR = """#version 450
layout(location = 0, index = 0) out vec4 c;
layout(location = 0, index = 1) out vec4 d;
void main() { c = vec4(1.0); d = vec4(0.5); }
"""


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_a_second_blend_colour_enables_its_extension(tmp_path, backend):
    generated = translate(tmp_path, "dual.frag", SECOND_COLOUR, backend)
    line = "#extension GL_EXT_blend_func_extended : require\n"
    assert generated.count(line) == 1
    assert "layout(location = 0, index = 1) out vec4 d;" in generated
    accepted(backend, generated)
    # Desktop GLSL has it in its core, so its output of the GLSL ES program leaves the line out.
    desktop = translate(tmp_path, "back.frag", generated, "opengl")
    assert "#extension" not in desktop
    assert "index = 1" in desktop


EARLY = """#version 450
layout(early_fragment_tests) in;
layout(location = 0) in vec4 v;
layout(location = 0) out vec4 c;
void main() {{ {statement} c = v; }}
"""


def test_webgl_leaves_out_early_tests_that_change_nothing(tmp_path):
    source = EARLY.format(statement="")
    generated = translate(tmp_path, "early.frag", source, "webgl")
    assert "early_fragment_tests" not in generated
    accepted("webgl", generated)
    assert "early_fragment_tests" in translate(tmp_path, "early.frag", source, "gles")


@pytest.mark.parametrize(
    "statement",
    ["if (v.x < 0.0) discard;", "gl_FragDepth = v.x;", "gl_SampleMask[0] = 1;"],
)
def test_webgl_refuses_early_tests_that_change_the_depth(tmp_path, statement):
    source = EARLY.format(statement=statement)
    with pytest.raises(TranslationDiagnostic, match="early_fragment_tests"):
        translate(tmp_path, "early.frag", source, "webgl")
