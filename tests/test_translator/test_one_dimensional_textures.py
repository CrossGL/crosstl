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


WGSL_PROGRAM = """#version 460
layout(local_size_x = 1) in;
layout(binding = 0, r32f) uniform image1DArray im;
layout(binding = 1) uniform sampler1DArray t;
layout(binding = 2) uniform sampler1DShadow d;
layout(binding = 3) uniform sampler1D line;
layout(binding = 4) buffer B { vec4 o[]; };
void main() {
    ivec2 z = imageSize(im);
    o[0] = vec4(z, textureSize(t, 1));
    imageStore(im, ivec2(1, 2), vec4(2));
    o[1] = imageLoad(im, ivec2(1, 0)) + textureLod(t, vec2(.2, 1), 1.0) + texelFetchOffset(t, ivec2(1, 1), 0, 1);
    o[2] = vec4(textureLod(d, vec3(.1, 0, .2), 0.0)) + textureLod(line, .3, 0.0) + textureSize(d, 0);
}
"""


def test_wgsl_widens_arrays_and_depth_textures_alone(tmp_path):
    code = translate(tmp_path, WGSL_PROGRAM, "wgsl", "comp", "compute")
    for declaration in (
        "im: texture_storage_2d_array<r32float, read_write>",
        "t: texture_2d_array<f32>",
        "d: texture_depth_2d",
        "line: texture_1d<f32>",
    ):
        assert declaration in code


SHADOWS = """layout(binding = 0) uniform sampler1DShadow s;
layout(binding = 1) uniform sampler1DArrayShadow a;
void main() {
    colour = vec4(texture(s, vec3(v.x, 0, .5)), texture(a, v.xyz), textureLod(s, v.xyz, 0.0), textureSize(a, 0).y);
    colour.x += textureGrad(s, v.xyz, 0.1, 0.2) + textureOffset(a, v.xyz, 1) + textureProj(s, v);
}
"""


def test_slang_compares_one_dimensional_depth_textures(tmp_path):
    code = translate(tmp_path, HEADER + SHADOWS, "slang")
    assert "Sampler1DShadow s" in code and "Sampler1DArrayShadow a" in code
    assert "a.SampleCmp(" in code and "s.SampleCmpGrad(" in code


HLSL_PROGRAM = """Texture1DArray<float4> t; Texture1D<float> d; RWTexture1DArray<float> im;
SamplerState s; SamplerComparisonState c; RWStructuredBuffer<float4> o; Texture1DArray<uint> u;
float4 pick(Texture1DArray<float4> q, float2 x) { return q.SampleLevel(s, x, 1); }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o[0] = pick(t, float2(0.5, id.x)) + t.Load(int3(id.x, 1, 0)) + d.SampleCmpLevelZero(c, 0.3, 0.5);
    uint w, e, l;
    t.GetDimensions(0, w, e, l);
    o[1] = float4(w, e, l, im[uint2(1, 2)]) + u.Load(int3(2, 1, 0));
    im[uint2(id.x, 1)] = 3;
}
"""


@pytest.mark.parametrize("target", ["wgsl", "slang"])
def test_hlsl_arrays_of_one_dimensional_textures(tmp_path, target):
    translate(tmp_path, HLSL_PROGRAM, target, "hlsl", "compute")


QUERIES = """#version 460
layout(local_size_x = 1) in;
layout(binding = 1) uniform sampler2DArray t;
layout(binding = 2) uniform isampler2D d;
layout(binding = 5, r32i) uniform iimage2D im;
layout(binding = 3) buffer B { vec4 o[]; };
void main() {
    vec4 v = vec4(textureSize(d, 0), 1, 2);
    v += textureSize(d, 0).x;
    v.xy *= textureSize(d, 0);
    v.x = v.y / textureQueryLevels(t);
    v.xyz = 1.0 / textureSize(t, 0);
    o[1] = v * imageSize(im).y + texelFetch(d, ivec2(1), 0) * 0.5 + texelFetch(d, textureSize(d, 0) - 1, 0).x;
    o[2] = v + textureSize(d, 0).xyxy + imageLoad(im, ivec2(1)).x;
    o[3].x = max(v.x, textureSize(d, 0).x);
    if (v.x < textureQueryLevels(t) - 1) o[3].y = pow(v.x, textureQueryLevels(t));
}
"""


@pytest.mark.parametrize("target", ["wgsl", "slang"])
def test_sizes_and_integer_texels_convert_beside_a_float(tmp_path, target):
    code = translate(tmp_path, QUERIES, target, "comp", "compute")
    # The coordinates of a fetch stay whole numbers where the result is a float.
    if target == "wgsl":
        assert "textureLoad(d, (vec2<i32>(textureDimensions(d, 0)) - 1), 0)" in code
