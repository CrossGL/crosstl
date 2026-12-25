"""Interface blocks, and structures with arrays, between the stages in GLSL ES, WebGL and HLSL output."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from tests.conformance import runtimes
from tools.coverage import validators

BLOCKS = {
    "one": ("V { vec4 p; flat int i; }", "", "vec4(%s.i) + %s.p"),
    "array": (
        "V { vec4 p; flat int i; vec2 q[2]; }",
        "[2]",
        "%s[1].q[1].xyxy + %s[0].p",
    ),
    "located": (
        "layout(location = 2) V { vec4 p; vec2 q[2]; }",
        "[2]",
        "%s[1].p + %s[0].q[0].xyxy",
    ),
}
# Every member is written, and read through an index that is not constant.
VERTEX = """#version 450
layout(location = 0) in vec2 at;
%s
struct S { vec3 a; float b[2]; };
layout(location = 12) out S s[2];
void main() {
    gl_Position = vec4(at, 0.0, 1.0);
    for (int i = 0; i < 2; i++) {
        o[i].p = vec4(at, i, 1.0) * (i + 1.0);
        o[i].q[0] = at.yx * (i - 2.0);
        o[i].q[1] = vec2(i, at.x);
        s[i].a = vec3(i, at);
        s[i].b[0] = at.x * i;
        s[i].b[1] = at.y + i;
    }
}
"""
FRAGMENT = """#version 450
%s
struct S { vec3 a; float b[2]; };
layout(location = 12) in S t[2];
layout(location = 0) out vec4 c;
void main() {
    int i = int(gl_FragCoord.x) & 1, j = int(gl_FragCoord.y) & 1;
    c = w[i].p + vec4(w[j].q[i], w[1].q[0]) + vec4(t[i].a, t[j].b[1 - i]);
}
"""
RUN = """
import json, moderngl, struct, sys
context = moderngl.create_standalone_context(require=430, backend="egl")
corners = context.buffer(struct.pack("6f", -1.0, -1.0, 3.0, -1.0, -1.0, 3.0))
images = []
for vertex, fragment in json.load(sys.stdin):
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


def accepted(backend, generated, stage):
    if validators.available(backend):
        verdict = validators.validate(backend, generated, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("backend", ["gles", "webgl", "hlsl"])
@pytest.mark.parametrize("block", BLOCKS)
def test_a_fragment_shader_reads_blocks(tmp_path, backend, block):
    declared, array, value = BLOCKS[block]
    layout, _, rest = declared.rpartition("V {")
    source = f"""#version 450
{layout}in V {{{rest} v{array};
layout(location = 1) in vec4 k;
layout(location = 0) out vec4 c;
void main() {{ c = k + {value % ("v", "v")}; }}
"""
    generated = translate(tmp_path, "block.frag", source, backend)
    accepted(backend, generated, "fragment")
    if backend == "gles":
        assert generated.startswith("#version 320 es\n")
        assert re.search(r"\bin V \{", generated)
    elif backend == "webgl":
        assert "in V {" not in generated
    else:
        assert re.search(r"V v(\[2\])?: TEXCOORD2;", generated)
        assert "float4 k: TEXCOORD1;" in generated


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_blocks_and_structures_keep_their_values(tmp_path, backend):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    # GLSL links a block by its name, not by the names that the two stages give the instance.
    block = "%s Data { vec4 p; vec2 q[2]; } %s[2];"
    vertex = VERTEX % block % ("out", "o")
    fragment = FRAGMENT % block % ("in", "w")
    texts = [
        [
            translate(tmp_path, "blocks.vert", vertex, target),
            translate(tmp_path, "blocks.frag", fragment, target),
        ]
        for target in ("opengl", backend)
    ]
    accepted(backend, texts[1][0], "vertex")
    accepted(backend, texts[1][1], "fragment")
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
    assert seen > 50


@pytest.mark.parametrize("backend", ["gles", "webgl"])
def test_a_structure_copied_as_a_whole_is_refused(tmp_path, backend):
    source = """#version 450
struct S { vec3 a; float b[2]; };
layout(location = 0) in S s[2];
layout(location = 0) out vec4 c;
void main() { S one = s[1]; c = vec4(one.a, one.b[0]); }
"""
    with pytest.raises(ValueError, match="used as a whole"):
        translate(tmp_path, "whole.frag", source, backend)
