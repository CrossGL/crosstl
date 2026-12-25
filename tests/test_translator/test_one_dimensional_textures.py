"""GLSL ES and WebGL output declares one-dimensional textures and images as two-dimensional ones of height one."""

import pytest

import crosstl
from crosstl.translator.refusals import OpenGLRefusal
from tools.coverage import validators

HEADER = """#version 450
layout(location = 0) in vec4 v;
layout(location = 0) out vec4 colour;
"""


def translate(tmp_path, text, target, suffix="frag", stage="fragment"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(text, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = {"opengl": "glsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", ["gles", "webgl"])
@pytest.mark.parametrize(
    "sampler, read, expected",
    [
        ("sampler1D", "texture(t, v.x)", "texture(t, vec2(@.x, 0.5))"),
        (
            "sampler1D",
            "textureGrad(t, v.x, v.y, v.z)",
            "textureGrad(t, vec2(@.x, 0.5), vec2(@.y, 0.0), vec2(@.z, 0.0))",
        ),
        (
            "sampler1D",
            "textureLodOffset(t, v.x, v.y, 1)",
            "textureLodOffset(t, vec2(@.x, 0.5), @.y, ivec2(1, 0))",
        ),
        (
            "sampler1D",
            "textureProj(t, v.xy)",
            "textureProj(t, (@.xy.xyy * vec3(1.0, 0.5, 1.0)))",
        ),
        ("sampler1D", "texelFetch(t, 3, 1)", "texelFetch(t, ivec2(3, 0), 1)"),
        ("sampler1D", "vec4(textureSize(t, 0))", "vec4(textureSize(t, 0).x)"),
        (
            "sampler1DArray",
            "texture(t, v.xy)",
            "texture(t, vec3(@.xy, 0.5).xzy)",
        ),
        (
            "sampler1DArray",
            "texelFetch(t, ivec2(3, 1), 0)",
            "texelFetch(t, ivec3(ivec2(3, 1), 0).xzy, 0)",
        ),
        (
            "sampler1DArray",
            "vec4(textureSize(t, 0), 0, 0)",
            "vec4(textureSize(t, 0).xz, 0, 0)",
        ),
        (
            "sampler1DShadow",
            "vec4(texture(t, v.xyz))",
            "vec4(texture(t, vec4(@.xyz, 0.5).xwz))",
        ),
        (
            "sampler1DShadow",
            "vec4(textureProj(t, v))",
            "vec4(textureProj(t, (@.xwzw * vec4(1.0, 0.5, 1.0, 1.0))))",
        ),
    ],
)
def test_reads_take_the_only_row(tmp_path, target, sampler, read, expected):
    code = translate(
        tmp_path,
        f"{HEADER}layout(binding = 0) uniform {sampler} t;\nvoid main() {{ colour = {read}; }}",
        target,
    )
    name = "cgl_location_0" if target == "webgl" else "v"
    assert expected.replace("@", name) in code
    assert "1D" not in code


def test_images_and_helper_parameters(tmp_path):
    code = translate(
        tmp_path,
        """#version 450
        layout(local_size_x = 4) in;
        layout(r32f, binding = 0) uniform image1D line;
        layout(rgba8, binding = 1) writeonly uniform image1DArray lines;
        layout(r32ui, binding = 2) uniform uimage1D counts;
        layout(binding = 3) uniform sampler1D ramps[2];
        float ramp(sampler1D ramp_, float x) { return textureLod(ramp_, x, 0.0).x; }
        void main() {
            int i = int(gl_GlobalInvocationID.x);
            float value = imageLoad(line, i).x + ramp(ramps[1], 0.25) + float(imageSize(line));
            imageStore(line, i, vec4(value));
            imageStore(lines, ivec2(i, imageSize(lines).y - 1), vec4(value));
            imageAtomicAdd(counts, i, 1u);
        }""",
        "gles",
        "comp",
        "compute",
    )
    for line in (
        "uniform image2D line;",
        "uniform image2DArray lines;",
        "uniform uimage2D counts;",
        "uniform sampler2D ramps[2];",
        "float ramp(sampler2D ramp_, float x) {",
        "textureLod(ramp_, vec2(x, 0.5), 0.0)",
        "imageStore(lines, ivec3(ivec2(i, (imageSize(lines).xz.y - 1)), 0).xzy, vec4(value));",
        "imageAtomicAdd(counts, ivec2(i, 0), 1u);",
    ):
        assert line in code


def test_desktop_output_keeps_one_dimension(tmp_path):
    code = translate(
        tmp_path,
        f"{HEADER}layout(binding = 0) uniform sampler1D t;\nvoid main() {{ colour = texture(t, v.x); }}",
        "opengl",
    )
    assert "uniform sampler1D t;" in code and "texture(t, v.x)" in code


def test_overloads_that_would_become_the_same_are_refused(tmp_path):
    text = f"""{HEADER}layout(binding = 0) uniform sampler1D a;
    layout(binding = 1) uniform sampler2D b;
    float read(sampler1D t) {{ return texture(t, v.x).x; }}
    float read(sampler2D t) {{ return texture(t, v.xy).x; }}
    void main() {{ colour = vec4(read(a) + read(b)); }}"""
    with pytest.raises(OpenGLRefusal, match="two overloads of 'read'"):
        translate(tmp_path, text, "gles")
