"""Level-0 reads through a sampler that the source fixes become texel fetches."""

import itertools

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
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


# Each pair holds a read through a sampler with pixel coordinates and the value computed from the texels.
PIXELS = """
#include <metal_stdlib>
using namespace metal;
constexpr sampler near(filter::nearest, address::clamp_to_edge, coord::pixel);
constexpr sampler soft(filter::linear, address::clamp_to_edge, coord::pixel);
constexpr sampler less(filter::nearest, address::clamp_to_edge, coord::pixel, compare_func::less);
constexpr sampler past(filter::linear, address::clamp_to_edge, coord::pixel, compare_func::greater_equal);
constexpr sampler zero(filter::nearest, address::clamp_to_zero, coord::pixel);
kernel void k(texture2d<float> t [[texture(0)]], depth2d<float> d [[texture(1)]], texture2d_array<float> a [[texture(2)]],
              depth2d_array<float> e [[texture(3)]],
              device float2* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  int2 q = int2(i % 4, i / 4) - 1, top = int2(t.get_width(), t.get_height()) - 1;
  float2 p = float2(q) + 0.5;
  uint2 at = uint2(clamp(q, int2(0), top)), next = uint2(clamp(q + 1, int2(0), top));
  float one = d.read(at), four = d.read(at) + d.read(uint2(next.x, at.y)) + d.read(uint2(at.x, next.y)) + d.read(next);
  float r = 0.4;
  uint n = i * 12;
  out[n + 0] = float2(t.sample(near, p).x, t.read(at).x);
  out[n + 1] = float2(t.sample(near, p, int2(1, 1)).y, t.read(next).y);
  out[n + 2] = float2(d.sample(near, p), one);
  out[n + 3] = float2(d.sample(soft, p + 0.5) * 4, four);
  float4 g = d.gather(near, p + 0.5);
  out[n + 4] = float2(g.x * 8 + g.y * 4 + g.z * 2 + g.w, d.read(uint2(at.x, next.y)) * 8 + d.read(next) * 4 + d.read(uint2(next.x, at.y)) * 2 + one);
  g = t.gather(soft, p, int2(0), component::z);
  uint2 low = uint2(clamp(q, int2(0), top));
  out[n + 5] = float2(g.w, t.read(low).z);
  out[n + 6] = float2(d.sample_compare(less, p, r), r < one ? 1.0 : 0.0);
  g = d.gather_compare(less, p + 0.5, r);
  out[n + 7] = float2(g.y, r < d.read(next) ? 1.0 : 0.0);
  out[n + 8] = float2(d.sample_compare(past, p + 0.5, r) * 4, float(r >= one) + float(r >= d.read(uint2(next.x, at.y))) + float(r >= d.read(uint2(at.x, next.y))) + float(r >= d.read(next)));
  out[n + 9] = float2(a.sample(near, p, 1).x, a.read(at, 1).x);
  out[n + 10] = float2(e.sample(near, p, 1, int2(1, 1)), e.read(next, 1));
  bool in = all(q >= 0) && all(q <= top);
  out[n + 11] = float2(t.sample(zero, p).x, in ? t.read(at).x : 0.0);
}
"""


# Rust output refuses texel fetches from depth textures.
@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_pixel_coordinates_read_the_texels_of_the_sampler(tmp_path, target):
    points, pairs = 24, 12
    buffers = [("f", [-1.0] * (points * pairs * 2))]
    [values] = kernel_values(tmp_path, PIXELS, target, buffers, points)
    for index in range(points * pairs):
        read, expected = values[2 * index : 2 * index + 2]
        assert read == pytest.approx(expected, abs=1e-5), divmod(index, pairs)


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
