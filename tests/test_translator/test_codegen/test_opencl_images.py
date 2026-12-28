"""Textures, storage images and samplers in OpenCL C output (OpenCL C 3.0 section 6.15.15)."""

import re

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


def _glsl(tmp_path, declarations, body):
    source = f"""#version 460
layout(local_size_x = 1) in;
{declarations}
layout(std430, binding = 9) buffer B {{ float o[]; }};
void main() {{ {body} }}
"""
    return translate(tmp_path, source, "probe.comp")


def _metal(tmp_path, samplers, parameters, body, program=""):
    source = f"""#include <metal_stdlib>
using namespace metal;
{samplers}
{program}
kernel void probe({parameters}, device float4* o [[buffer(0)]], uint2 id [[thread_position_in_grid]]) {{ {body} }}
"""
    return translate(tmp_path, source, "probe.metal")


def test_a_combined_sampler_is_an_image_and_a_sampler(tmp_path):
    code = _glsl(
        tmp_path,
        "layout(binding = 0) uniform sampler2DArray s;",
        "o[0] = textureLod(s, vec3(0.5), 0.0).y + texelFetch(s, ivec3(0, 0, 1), 0).x + float(textureSize(s, 0).z);",
    )
    assert "__read_only image2d_array_t s, sampler_t s_sampler" in code
    assert "read_imagef(s, s_sampler, " in code
    assert "get_image_array_size(s)" in code


def test_a_written_image_is_read_after_a_fence(tmp_path):
    code = _glsl(
        tmp_path,
        "layout(rgba32f, binding = 0) uniform image2D a; layout(r32ui, binding = 1) uniform writeonly uimage3D v;",
        "imageStore(a, ivec2(0), imageLoad(a, ivec2(0)) * 2.0); o[0] = imageLoad(a, ivec2(0)).x; "
        "imageStore(v, ivec3(0), uvec4(7));",
    )
    assert "__read_write image2d_t a, __write_only image3d_t v" in code
    assert "atomic_work_item_fence(CLK_IMAGE_MEM_FENCE," in code
    assert "write_imageui(v, " in code


def test_an_image_parameter_has_the_access_its_callers_need(tmp_path):
    code = _metal(
        tmp_path,
        "",
        "texture2d<float> t [[texture(0)]], texture2d<float, access::write> w [[texture(1)]], sampler s [[sampler(0)]]",
        "put(w, id, look(t, s, float2(0.5f))); o[0] = 1.0f;",
        """float4 look(texture2d<float> a, sampler b, float2 p) { return a.sample(b, p); }
void put(texture2d<float, access::write> a, uint2 p, float4 v) { a.write(v, p); }""",
    )
    assert "float4 look(__read_only image2d_t a, sampler_t b, float2 p) {" in code
    assert "void put(__write_only image2d_t a, uint2 p, float4 v) {" in code
    assert "look(t, s, " in code


@pytest.mark.parametrize(
    ("arguments", "flags"),
    [
        (
            "coord::normalized, address::repeat, filter::linear",
            "CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR",
        ),
        (
            "coord::pixel, address::clamp_to_edge, filter::nearest",
            "CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST",
        ),
        (
            "address::clamp_to_zero",
            "CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST",
        ),
    ],
)
def test_a_fixed_sampler_is_a_program_constant(tmp_path, arguments, flags):
    code = _metal(
        tmp_path,
        f"constexpr sampler s({arguments});",
        "texture2d<float> t [[texture(0)]]",
        "o[0] = t.sample(s, float2(0.5f));",
    )
    assert f"__constant sampler_t s = {flags};" in code
    assert "read_imagef(t, s, " in code


def test_a_sampler_with_two_addressing_modes_becomes_fetches(tmp_path):
    code = _metal(
        tmp_path,
        "constexpr sampler s(s_address::repeat, t_address::clamp_to_edge, filter::nearest);",
        "texture2d<float> t [[texture(0)]]",
        "o[0] = t.sample(s, float2(0.5f));",
    )
    assert "sampler_t" not in code
    assert "read_imagef(t, cgl_rule_sampler_" in code


def test_an_index_picks_a_texture_of_an_array(tmp_path):
    source = """Texture2D<float4> t[2] : register(t0); SamplerState s : register(s0);
RWStructuredBuffer<float> o : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  o[id.x] = t[id.x % 2].SampleLevel(s, float2(0.5, 0.5), 0).x + t[1].Load(int3(0, 0, 0)).y;
}
"""
    code = translate(tmp_path, source, "probe.hlsl")
    assert "__read_only image2d_t t_0, __read_only image2d_t t_1" in code
    assert "read_imagef(t_0, s, " in code and ": read_imagef(t_1, s, " in code


@pytest.mark.parametrize(
    ("declaration", "read"),
    [
        ("uniform samplerCube s;", "textureLod(s, vec3(1.0), 0.0).x"),
        ("uniform sampler2DShadow s;", "textureLod(s, vec3(0.5), 0.0)"),
        (
            "uniform sampler2D s;",
            "textureGatherOffsets(s, vec2(0.5), ivec2[4](ivec2(0), ivec2(1), ivec2(2), ivec2(3))).x",
        ),
    ],
)
def test_reads_opencl_c_does_not_have_are_refused(tmp_path, declaration, read):
    with pytest.raises(OpenCLLoweringRefused):
        _glsl(tmp_path, f"layout(binding = 0) {declaration}", f"o[0] = {read};")


def test_a_gather_reads_the_four_texels_of_the_linear_filter(tmp_path):
    code = _metal(
        tmp_path,
        "constexpr sampler fixed_state(address::repeat, filter::linear);",
        "texture2d<float> t [[texture(0)]], texture2d_array<uint> a [[texture(1)]], sampler s [[sampler(0)]]",
        "float2 p = float2(id) / 8.0f; o[0] = t.gather(s, p) + t.gather(s, p, int2(1, 2), component::w)"
        " + float4(a.gather(fixed_state, p, 2));",
    )
    assert "cgl_gather_float_x(t, s, p, (int2)(0, 0))" in code
    assert "cgl_gather_float_w(t, s, p, " in code
    assert "cgl_gather_layer_uint_x(a, fixed_state, " in code
    body = code.split("float4 cgl_gather_float_x(", 1)[1].split("return texels;", 1)[0]
    texels = re.findall(r"corner \+ \(float2\)(\([^)]*\))", body)
    assert texels == ["(0.0f, 1.0f)", "(1.0f, 1.0f)", "(1.0f, 0.0f)", "(0.0f, 0.0f)"]


@pytest.mark.parametrize(
    "samplers, parameter, value, reason",
    [
        (
            "constexpr sampler s(coord::pixel);",
            "texture2d<float> t [[texture(0)]]",
            "t.gather(s, float2(id))",
            "at pixel coordinates",
        ),
        (
            "constexpr sampler s(filter::linear);",
            "texturecube<float> t [[texture(0)]]",
            "t.sample(s, float3(1.0f), level(0.0f))",
            "OpenCL C has no 'textureCube'",
        ),
        (
            "constexpr sampler s(compare_func::less);",
            "depth2d<float> t [[texture(0)]]",
            "float4(t.sample_compare(s, float2(0.5f), 0.5f))",
            "compares or clamps levels",
        ),
    ],
)
def test_images_that_opencl_c_cannot_read_are_refused(
    tmp_path, samplers, parameter, value, reason
):
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        _metal(tmp_path, samplers, parameter, f"o[0] = {value};")


def test_mip_levels_follow_the_selected_texture_without_sampling(tmp_path):
    code = _glsl(
        tmp_path,
        "layout(binding = 0) uniform sampler2D textures[2];",
        "uint i = gl_GlobalInvocationID.x; o[i] = float(textureQueryLevels(textures[i % 2u]));",
    )
    assert "#pragma OPENCL EXTENSION cl_khr_mipmap_image : enable" in code
    assert "get_image_num_mip_levels(textures_0)" in code
    assert "get_image_num_mip_levels(textures_1)" in code
    assert "read_image" not in code


def test_multisample_fetch_uses_the_sample_index_and_no_sampler(tmp_path):
    code = _glsl(
        tmp_path,
        "layout(binding = 0) uniform sampler2DMS tex; layout(binding = 1) uniform isampler2DMSArray layers;",
        "int sampleIndex = textureSamples(tex) - 1; "
        "o[0] = texelFetch(tex, ivec2(1), sampleIndex).x + float(texelFetch(layers, ivec3(0), 1).x)"
        " + float(textureSize(layers).z);",
    )
    assert "#pragma OPENCL EXTENSION cl_khr_gl_msaa_sharing : enable" in code
    assert "__read_only image2d_msaa_t tex" in code
    assert "__read_only image2d_array_msaa_t layers" in code
    assert "sampler_t" not in code
    assert "get_image_num_samples(tex)" in code
    assert "get_image_array_size(layers)" in code
    assert "read_imagef(tex," in code and ", sampleIndex)" in code
    assert "read_imagei(layers," in code and ", 1)" in code


@pytest.mark.parametrize(
    ("kind", "expression", "reason"),
    (
        ("sampler2D", "textureSamples(tex)", "multisampled texture"),
        ("sampler2DMS", "textureQueryLevels(tex)", "mipmappable texture"),
        ("sampler2DMS", "texelFetch(tex, ivec2(0)).x", "sample index"),
        ("sampler2DMS", "texelFetch(tex, ivec2(0), 1.5).x", "integer scalar"),
        ("sampler2DMS", "textureSize(tex, 0).x", "takes no level"),
    ),
)
def test_image_query_and_fetch_require_the_right_texture(
    tmp_path, kind, expression, reason
):
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        _glsl(
            tmp_path,
            f"layout(binding = 0) uniform {kind} tex;",
            f"o[0] = float({expression});",
        )
