"""Multisampled storage images that a program only reads, in WGSL and OpenGL ES."""

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal
from tools.coverage import validators

GLSL = """#version 460
layout(local_size_x = 1) in;
layout(binding = 0, rgba8) uniform readonly image2DMS color;
layout(binding = 2, r32ui) uniform coherent uimage2DMS ids;
layout(std430, binding = 1) buffer O { float o[]; };
float at(readonly image2DMS image, int s) { return imageLoad(image, ivec2(1, 2), s).x; }
void main() {
    o[0] = imageLoad(color, ivec2(1, 2), 3).x + at(color, 2) + float(imageLoad(ids, ivec2(0), 1).x);
    o[1] = float(imageSize(color).y);
}
"""

HLSL = """
RWTexture2DMS<float4, 4> color : register(u0);
RWTexture2DMS<uint2, 4> ids : register(u3);
Texture2D<float4> plain : register(t0);
RWStructuredBuffer<float> o : register(u1);
[numthreads(1, 1, 1)]
void main() {
    o[0] = color.sample[1][uint2(0, 1)].x + plain.Load(int3(0, 0, 0)).x + ids.Load(int2(0, 0), 3).y;
}
"""

SLANG = """
RWTexture2DMS<float4, 4> color;
RWTexture2DMS<vector<int, 2>, 4> ids;
Texture2DMS<float4, 4> plain;
RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)]
void main() {
    o[0] = color[int2(0, 1), 2].z + color.Load(int2(0, 1), 1).x + ids[int2(1, 1), 0].y + plain[int2(1, 1)].x;
}
"""


def _translate(tmp_path, source, suffix, target):
    path = tmp_path / f"images{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def _is_accepted(language, code):
    if not validators.missing(language):
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log


@pytest.mark.parametrize(
    "source, suffix", [(GLSL, ".comp"), (HLSL, ".hlsl"), (SLANG, ".slang")]
)
def test_an_image_that_is_only_read_is_a_multisampled_texture(tmp_path, source, suffix):
    wgsl = _translate(tmp_path, source, suffix, "wgsl")
    assert "color: texture_multisampled_2d<f32>;" in wgsl
    assert "textureLoad(color, vec2<" in wgsl
    _is_accepted("wgsl", wgsl)
    es = _translate(tmp_path, source, suffix, "gles")
    assert "uniform sampler2DMS color;" in es
    assert "texelFetch(color, " in es
    _is_accepted("glsl", es)


def test_the_sample_count_of_an_image_can_be_read_in_wgsl(tmp_path):
    source = GLSL.replace("imageSize(color).y", "imageSamples(color)")
    wgsl = _translate(tmp_path, source, ".comp", "wgsl")
    assert "textureNumSamples(color)" in wgsl
    _is_accepted("wgsl", wgsl)


def test_an_image_gets_a_texture_unit_that_no_texture_has(tmp_path):
    source = GLSL.replace(
        "layout(std430", "layout(binding = 0) uniform sampler2D plain;\nlayout(std430"
    ).replace("o[1] = ", "o[2] = texelFetch(plain, ivec2(0), 0).x; o[1] = ")
    es = _translate(tmp_path, source, ".comp", "gles")
    assert "layout(binding = 0) uniform sampler2D plain;" in es
    assert "layout(binding = 2) uniform usampler2DMS ids;" in es
    # Behind the units that the textures and images of the program name.
    assert "layout(CROSSGL_BINDING(0, 3, 1)) uniform sampler2DMS color;" in es
    _is_accepted("glsl", es)


def test_wgsl_expands_an_array_of_multisampled_images(tmp_path):
    source = """#version 460
layout(local_size_x = 1) in;
layout(binding = 0, rgba8) uniform readonly image2DMS color[2];
layout(binding = 2) uniform sampler2DMS plain[2];
layout(std430, binding = 9) buffer O { int k; float o[]; };
void main() {
    o[0] = imageLoad(color[1], ivec2(1, 2), 3).x + imageLoad(color[k], ivec2(1, 2), 1).y
        + texelFetch(plain[0], ivec2(1, 2), 3).x + texelFetch(plain[k], ivec2(1, 2), 3).x;
}
"""
    wgsl = _translate(tmp_path, source, ".comp", "wgsl")
    for name in ("color_0", "color_1", "plain_0", "plain_1"):
        assert f"var {name}: texture_multisampled_2d<f32>;" in wgsl
    _is_accepted("wgsl", wgsl)


def test_a_written_sample_is_refused_in_wgsl(tmp_path):
    source = SLANG.replace("o[0] =", "ids[int2(1, 1), 1] = int2(1, 2); o[0] =")
    with pytest.raises(WGSLRefusal, match="storage textures have one"):
        _translate(tmp_path, source, ".slang", "wgsl")


def test_slang_writes_samples_through_two_part_subscripts(tmp_path):
    source = """
[format("rg32f")] RWTexture2DMS<float2, 4> color;
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    color[id.xy, 1] = float2(1.0, 2.0);
    color[id.xy, 2] += 1.5;
    color[id.xy, 3].y = 4.0;
}
"""
    glsl = _translate(tmp_path, source, ".slang", "opengl")
    assert "layout(rg32f, binding = 0) uniform image2DMS color;" in glsl
    assert glsl.count("imageStore(color, ivec2(") == 3
    assert ", 1, vec4(vec2(1.0, 2.0), 0.0, 1.0));" in glsl
    _is_accepted("glsl", glsl)
