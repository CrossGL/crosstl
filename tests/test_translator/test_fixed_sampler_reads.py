"""Level-0 reads through a sampler that the source fixes become texel fetches."""

import itertools

import pytest

import crosstl
from tools.coverage import validators

VALIDATORS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
STATES = [
    f"CLK_NORMALIZED_COORDS_{normalized} | CLK_ADDRESS_{address} | CLK_FILTER_{chosen}"
    for normalized, address, chosen in itertools.product(
        ["FALSE", "TRUE"], ["CLAMP", "CLAMP_TO_EDGE"], ["NEAREST", "LINEAR"]
    )
] + [
    f"CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_{address} | CLK_FILTER_LINEAR"
    for address in ("REPEAT", "MIRRORED_REPEAT")
]


def translate(tmp_path, state, target):
    path = tmp_path / "fixed.cl"
    path.write_text(
        f"constant sampler_t s = {state};\n"
        "kernel void k(read_only image2d_t i, global float4* o) {\n"
        "    float2 p = (float2)((float)get_global_id(0), 1.5f);\n"
        "    o[0] = read_imagef(i, s, p);\n}\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "wgsl"])
@pytest.mark.parametrize("state", STATES)
def test_output_compiles(tmp_path, state, target):
    generated = translate(tmp_path, state, target)
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("filtering,fetches", [("NEAREST", 1), ("LINEAR", 4)])
def test_a_filter_reads_its_texels(tmp_path, filtering, fetches):
    code = translate(
        tmp_path,
        f"CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_{filtering}",
        "opengl",
    )
    assert code.count("texelFetch(") == fetches


DEPTH = """
#include <metal_stdlib>
using namespace metal;
kernel void reduce(depth2d<float, access::sample> fine [[texture(0)]],
                   depth2d_array<float> layers [[texture(1)]],
                   device float* o [[buffer(0)]],
                   uint2 tid [[thread_position_in_grid]]) {
    constexpr sampler texels(filter::FILTER, coord::pixel);
    float2 place = float2(tid * 2);
    o[tid.x] = max(fine.sample(texels, place), layers.sample(texels, place + 1.0, 1));
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang", "wgsl"])
@pytest.mark.parametrize("filtering,fetches", [("nearest", 2), ("linear", 8)])
def test_a_depth_texture_is_read_at_pixel_coordinates(
    tmp_path, filtering, fetches, target
):
    path = tmp_path / "depth.metal"
    path.write_text(DEPTH.replace("FILTER", filtering), encoding="utf-8")
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "opengl":
        assert generated.count("texelFetch(") == fetches
        assert "sampler2DShadow" not in generated
    name = VALIDATORS.get(target, target)
    if validators.missing(name):
        pytest.skip(f"no {name} compiler")
    verdict = validators.validate(name, generated, "compute")
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_functions_name_their_samplers_alike(tmp_path, target):
    path = tmp_path / "named_alike.metal"
    path.write_text(
        """
#include <metal_stdlib>
using namespace metal;
static float4 filtered(texture2d<float> t, float2 uv) {
    constexpr sampler texels(filter::linear, mip_filter::linear);
    return t.sample(texels, uv, level(1.5));
}
kernel void k(texture2d<float> t [[texture(0)]], device float4* o [[buffer(0)]],
              uint2 tid [[thread_position_in_grid]]) {
    constexpr sampler texels(filter::nearest, coord::pixel);
    o[tid.x] = t.sample(texels, float2(tid)) + filtered(t, float2(tid) / 64.0);
}
""",
        encoding="utf-8",
    )
    generated = crosstl.translate(str(path), backend=target, format_output=False)
    if validators.missing(VALIDATORS[target]):
        pytest.skip(f"no {VALIDATORS[target]} compiler")
    verdict = validators.validate(VALIDATORS[target], generated, "compute")
    assert verdict.accepted, verdict.log
