"""Stage outputs and arguments that a function constant turns on, as ``float d [[depth(any), function_constant(D)]]``.

Metal alone has such members. The other targets declare them in every variant, and give an output a value that changes
nothing when the constant is false.
"""

import re

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled

HEADER = """
#include <metal_stdlib>
using namespace metal;
constant bool A [[function_constant(0)]];
constant bool B [[function_constant(1)]];
constant bool ONLY_A = A && !B;
struct Input { float4 position [[position]]; float2 uv; };
"""
FRAGMENT = HEADER + """
struct Output {
    float4 color [[color(0)]];
    float4 second [[color(1), function_constant(B)]];
    float depth [[depth(any), function_constant(A)]];
};
fragment Output paint(Input in [[stage_in]]) {
    Output out;
    out.color = in.uv.xyxy;
    if (B) out.second = in.uv.yyyy;
    if (A) out.depth = in.uv.x;
    return out;
}
"""
CONSTRUCTED = HEADER + """
struct Value { float4 a; float z; };
struct Output {
    float4 color [[color(0)]];
    float less [[depth(less), function_constant(ONLY_A)]];
    float any [[depth(any), function_constant(B)]];
    Output(Value value) {
        color = value.a;
        if (ONLY_A) less = value.z;
        if (B) any = value.z;
    }
};
fragment Output paint(Input in [[stage_in]]) {
    Value value = { in.uv.xyxy, in.uv.x };
    if (in.uv.x > 0.9f) return value;
    value.z *= 0.5f;
    Output out = value;
    return out;
}
"""
VERTEX = HEADER + """
struct Vertex { float4 position [[attribute(0)]]; float3 normal [[attribute(1), function_constant(A)]]; };
struct Output {
    float4 position [[position]];
    float3 normal [[user(normal), function_constant(A)]];
    float size [[point_size, function_constant(ONLY_A)]];
};
vertex Output place(Vertex in [[stage_in]], uint id [[vertex_id, function_constant(ONLY_A)]]) {
    Output out;
    out.position = in.position;
    if (A) out.normal = in.normal;
    if (ONLY_A) out.size = id;
    return out;
}
"""

# Only one of two arguments with the same index exists in a pipeline.
SHARED_TEXTURE_INDEX = HEADER + """
constant bool NOT_A = !A;
fragment float4 paint(
    Input in [[stage_in]],
    texture2d<float> tex [[texture(1), function_constant(NOT_A)]],
    depth2d<float> depth [[texture(1), function_constant(A)]],
    sampler smp [[sampler(0)]]
) {
    float4 color = 0;
    if (A) color = depth.sample(smp, in.uv); else color = tex.sample(smp, in.uv);
    return color;
}
"""

# One of the buffers is read as words, so both become declarations of the module.
SHARED_BUFFER_INDEX = HEADER + """
constant bool aligned [[function_constant(9)]];
constant bool loose = !aligned;
uint pair(const device ushort* halves, uint i) { return halves[i]; }
kernel void widen(uint i [[thread_position_in_grid]], constant uint& first [[buffer(0)]],
                  const device uchar* bytes [[buffer(1), function_constant(loose)]],
                  const device ushort* halves [[buffer(1), function_constant(aligned)]],
                  device uint* result [[buffer(2)]]) {
    result[i] = aligned ? pair(halves, first + i)
                        : as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(bytes + first + i));
}
"""


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
@pytest.mark.parametrize("source", [FRAGMENT, CONSTRUCTED])
def test_fragment_outputs(tmp_path, target, source):
    assert compiled(tmp_path, source, target)


@pytest.mark.parametrize("target", [t for t in GRAPHICS_TARGETS if t != "wgsl"])
def test_vertex_outputs(tmp_path, target):
    assert compiled(tmp_path, VERTEX, target, ("vertex",))


def test_metal_keeps_the_conditions(tmp_path):
    (code,) = compiled(tmp_path, FRAGMENT, "metal")
    assert re.search(r"\[\[color\(1\)\]\] \[\[function_constant\(B\)\]\]", code), code
    assert re.search(r"\[\[depth\(any\)\]\] \[\[function_constant\(A\)\]\]", code), code
    (code,) = compiled(tmp_path, VERTEX, "metal", ("vertex",))
    assert re.search(
        r"\[\[point_size\]\] \[\[function_constant\(ONLY_A\)\]\]", code
    ), code


def test_an_unset_depth_is_the_depth_of_the_fragment(tmp_path):
    (code,) = compiled(tmp_path, FRAGMENT, "opengl")
    assert "gl_FragCoord.z" in code, code


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_arguments_that_share_an_index(tmp_path, target):
    assert compiled(tmp_path, SHARED_TEXTURE_INDEX, target)


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_buffers_that_share_an_index(tmp_path, target):
    assert compiled(tmp_path, SHARED_BUFFER_INDEX, target, ("compute",))


def test_textures_that_share_an_index_get_their_own_vulkan_bindings(tmp_path):
    (code,) = compiled(tmp_path, SHARED_TEXTURE_INDEX, "vulkan")
    bindings = re.findall(
        r"OpDecorate (%\S+) (?:DescriptorSet (\d+)|Binding (\d+))", code
    )
    places = {}
    for name, group, binding in bindings:
        places.setdefault(name, []).append(group or binding)
    assert len({tuple(place) for place in places.values()}) == len(places) == 3


def test_two_arguments_without_conditions_may_not_share_an_index(tmp_path):
    source = SHARED_TEXTURE_INDEX.replace(", function_constant(NOT_A)", "")
    source = source.replace(", function_constant(A)", "")
    with pytest.raises(ValueError, match="texture"):
        compiled(tmp_path, source, "metal")
