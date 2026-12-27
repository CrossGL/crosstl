"""WebGL 2 output of what community approved extensions of WebGL add to GLSL ES 3.00."""

import re

import pytest

import crosstl
from tools.coverage import validators

DISTANCES = "GL_ANGLE_clip_cull_distance"
LINEAR = "GL_NV_shader_noperspective_interpolation"
SAMPLES = "GL_OES_sample_variables"
INTERPOLATION = "GL_OES_shader_multisample_interpolation"

PROGRAMS = {
    "distances.vert": (
        """#version 450
layout(location = 0) in vec4 p;
out gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; float gl_CullDistance[1]; };
void main() {
    gl_Position = p;
    gl_ClipDistance[0] = p.x;
    gl_ClipDistance[1] = p.y;
    gl_CullDistance[0] = p.z;
}
""",
        {DISTANCES},
        ["gl_ClipDistance[1] = p.y;", "gl_CullDistance[0] = p.z;"],
    ),
    "distances.frag": (
        """#version 450
in float gl_ClipDistance[2];
layout(location = 0) out vec4 c;
void main() { c = vec4(gl_ClipDistance[0], gl_ClipDistance[1], 0.0, 1.0); }
""",
        {DISTANCES},
        ["gl_ClipDistance[1]"],
    ),
    "samples.frag": (
        """#version 450
layout(location = 0) out vec4 c;
void main() {
    c = vec4(gl_SampleID, gl_SamplePosition, gl_NumSamples);
    gl_SampleMask[0] = gl_SampleMaskIn[0] & 3;
}
""",
        {SAMPLES},
        ["gl_SampleID", "gl_SamplePosition", "gl_NumSamples", "gl_SampleMask[0] ="],
    ),
    "points.frag": (
        """#version 450
layout(location = 0) in vec4 v;
layout(location = 1) sample in vec2 w;
layout(location = 2) noperspective in vec2 n;
layout(location = 0) out vec4 c;
void main() {
    c = interpolateAtCentroid(v) + interpolateAtSample(v, 1) + interpolateAtOffset(v, vec2(0.1)) + vec4(w, n);
}
""",
        {LINEAR, INTERPOLATION},
        ["interpolateAtSample(", "sample in vec2", "noperspective in vec2"],
    ),
    "clip.hlsl": (
        """struct V { float4 p : SV_Position; float2 c : SV_ClipDistance0; float d : SV_CullDistance0; };
V main(float4 p : POSITION) { V v; v.p = p; v.c = p.xy; v.d = p.z; return v; }
""",
        {DISTANCES},
        ["gl_ClipDistance[1] =", "gl_CullDistance[0] ="],
    ),
    "sample.metal": (
        """#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 n [[sample_perspective]]; };
struct O { float4 c [[color(0)]]; uint m [[sample_mask]]; };
fragment O f(V v [[stage_in]], uint s [[sample_id]], uint m [[sample_mask]]) {
    O o;
    o.c = float4(v.n, s, m);
    o.m = m & 1;
    return o;
}
""",
        {SAMPLES, INTERPOLATION},
        ["gl_SampleID", "gl_SampleMask[0] =", "gl_SampleMaskIn[0]"],
    ),
}
VERTEX = {"distances.vert", "clip.hlsl"}


def translate(tmp_path, name, source, backend="webgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("name", PROGRAMS)
def test_output_enables_the_extensions_it_uses(tmp_path, name):
    source, extensions, texts = PROGRAMS[name]
    generated = translate(tmp_path, name, source)
    assert generated.startswith("#version 300 es\n")
    enabled = re.findall(r"^#extension (\w+) : require$", generated, re.M)
    assert sorted(enabled) == sorted(extensions)
    for text in texts:
        assert text in generated
    if validators.available("webgl"):
        stage = "vertex" if name in VERTEX else "fragment"
        verdict = validators.validate("webgl", generated, stage)
        assert verdict.accepted, verdict.log


def test_other_programs_enable_nothing(tmp_path):
    source = """#version 450
layout(location = 0) in vec4 v;
layout(location = 0) out vec4 c;
void main() { float resample = v.x; c = v * resample; }
"""
    assert "#extension" not in translate(tmp_path, "plain.frag", source)


def test_opengl_es_keeps_its_own_extensions(tmp_path):
    source, _, _ = PROGRAMS["distances.vert"]
    generated = translate(tmp_path, "distances.vert", source, "gles")
    assert "#extension GL_EXT_clip_cull_distance : require\n" in generated
    assert DISTANCES not in generated


@pytest.mark.parametrize("backend", ["gles", "opengl", "hlsl", "webgl"])
def test_webgl_shaders_with_distances_are_read(tmp_path, backend):
    source = f"""#version 300 es
#extension {DISTANCES} : require
in vec4 p;
out highp float gl_ClipDistance[1];
void main() {{
    gl_Position = p;
    gl_ClipDistance[0] = p.x;
}}
"""
    generated = translate(tmp_path, "webgl.vert", source, backend)
    assert (DISTANCES in generated) == (backend == "webgl")
    name = "SV_ClipDistance" if backend == "hlsl" else "gl_ClipDistance[0] = p.x;"
    assert name in generated


def test_a_checked_shader_is_the_shader_without_the_extensions():
    plain = "#version 300 es\nvoid main() {}\n"
    assert validators.webgl_checked_source(plain) == plain
    checked = validators.webgl_checked_source(
        f"#version 300 es\n#extension {SAMPLES} : require\nvoid main() {{}}\n"
    )
    assert checked == "#version 450\n\nvoid main() {}\n"
