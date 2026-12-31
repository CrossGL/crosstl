"""The slots of a Metal file's vertex, fragment and kernel functions where one pipeline has one set of them.

Each Metal function numbers its buffers, textures and samplers from 0. In a Vulkan or WebGPU pipeline a slot is one
resource for all stages, so a vertex and a fragment function need different slots for their ``[[buffer(0)]]``.
"""

import re

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Camera { float4x4 view; };
struct Light { float4 color; float power; };
struct Varying { float4 position [[position]]; float2 uv; };
"""

STAGES = METAL + """
vertex Varying first(uint id [[vertex_id]], constant Camera& camera [[buffer(0)]],
                     const device float4* corners [[buffer(1)]], texture2d<float> heights [[texture(0)]],
                     sampler near [[sampler(0)]]) {
    Varying out;
    out.position = camera.view * corners[id] + heights.sample(near, float2(0.5), level(0));
    out.uv = corners[id].xy;
    return out;
}
vertex Varying second(uint id [[vertex_id]], constant Camera& camera [[buffer(0)]],
                      const device float2* places [[buffer(1)]]) {
    Varying out;
    out.position = camera.view * float4(places[id], 0.0, 1.0);
    out.uv = places[id];
    return out;
}
fragment float4 lit(Varying in [[stage_in]], constant Camera& camera [[buffer(0)]],
                    constant Light& light [[buffer(1)]], texture2d<float> albedo [[texture(0)]],
                    sampler smooth [[sampler(0)]]) {
    return albedo.sample(smooth, in.uv) * light.color * light.power + camera.view[0];
}
"""

KERNEL = """
kernel void clear(device float* cells [[buffer(0)]], constant float& start [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) { cells[i] = start; }
"""

# The pointers are read as words of the buffer, so the arguments become declarations of the module.
WORDS = METAL + """
uint word(const device uchar* bytes, uint i) { return reinterpret_cast<const device uint*>(bytes + i * 4)[0]; }
vertex Varying first(uint id [[vertex_id]], const device uchar* bytes [[buffer(0)]],
                     constant float4& tint [[buffer(1)]]) {
    Varying out;
    out.position = float4(word(bytes, id)) + tint;
    out.uv = float2(0.0);
    return out;
}
vertex Varying second(uint id [[vertex_id]], const device uint2* pairs [[buffer(0)]]) {
    Varying out;
    out.position = float4(word(reinterpret_cast<const device uchar*>(pairs), id));
    out.uv = float2(1.0);
    return out;
}
fragment float4 lit(Varying in [[stage_in]], const device ushort* halves [[buffer(0)]],
                    constant float& scale [[buffer(1)]]) {
    return float4(word(reinterpret_cast<const device uchar*>(halves), 3)) * scale;
}
kernel void copy(const device uint4* quads [[buffer(0)]], device uint* result [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    result[i] = word(reinterpret_cast<const device uchar*>(quads), i);
}
"""

UNNUMBERED = METAL + """
vertex Varying first(uint id [[vertex_id]], constant Camera& camera, const device float4* corners) {
    Varying out;
    out.position = camera.view * corners[id];
    out.uv = corners[id].xy;
    return out;
}
fragment float4 lit(Varying in [[stage_in]], constant Light& light, texture2d<float> albedo, sampler smooth) {
    return albedo.sample(smooth, in.uv) * light.color;
}
"""


def _slots(code):
    """``[(name, binding), ...]`` of a SPIR-V or WGSL module."""
    if "OpCapability" not in code:
        declared = r"@group\(0\) @binding\((\d+)\)\s*var(?:<[^>]*>)? (\w+)"
        return [(name, int(slot)) for slot, name in re.findall(declared, code)]
    names = dict(re.findall(r'OpName %(\w+) "(\w+)"', code))
    assert not re.search(r"DescriptorSet [1-9]", code)
    return [
        (names[place].removesuffix("Uniform"), int(slot))
        for place, slot in re.findall(r"OpDecorate %(\w+) Binding (\d+)", code)
    ]


def _module(tmp_path, source, target, stages=("vertex", "fragment")):
    (code,) = compiled(tmp_path, source, target, stages)
    return _slots(code)


def test_the_stages_of_a_vulkan_pipeline_have_one_set_of_slots(tmp_path):
    slots = _module(tmp_path, STAGES + KERNEL, "vulkan")
    # The three functions name one camera. Both vertex functions keep their numbers, since no pipeline has both.
    assert slots.count(("camera", 0)) == 3
    assert ("corners", 1) in slots
    assert ("places", 1) in slots
    vertex = {slot for name, slot in slots if name in {"corners", "heights", "near"}}
    fragment = {slot for name, slot in slots if name in {"light", "albedo", "smooth"}}
    assert len(vertex) == len(fragment) == 3
    assert not (vertex | {0}) & fragment
    # A kernel is a pipeline of its own.
    assert ("cells", 0) in slots
    assert ("start", 1) in slots


def test_a_fragment_function_before_the_vertex_function_keeps_its_slots(tmp_path):
    head, first, second, lit = re.split(r"(?=^vertex |^fragment )", STAGES, flags=re.M)
    slots = dict(_module(tmp_path, head + lit + first, "vulkan"))
    assert slots["camera"] == 0
    assert slots["light"] == 1
    assert len(set(slots.values())) == len(slots) == 7


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
def test_word_views_of_several_functions_have_slots_of_their_own(tmp_path, target):
    slots = _module(tmp_path, WORDS, target)
    by_name = dict(slots)
    fragment = {by_name["halves"], by_name.get("scale", by_name.get("lit_scale"))}
    vertex = {by_name["bytes"], by_name["tint"], by_name["pairs"]}
    assert len(fragment) == 2
    assert not vertex & fragment
    assert (by_name["bytes"], by_name["quads"], by_name["result"]) == (0, 0, 1)
    assert target == "wgsl" or (by_name["tint"], by_name["pairs"]) == (1, 0)


def test_arguments_without_a_number_go_around_the_other_stage(tmp_path):
    slots = _module(tmp_path, UNNUMBERED, "vulkan")
    assert sorted(slot for _name, slot in slots) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
@pytest.mark.parametrize("source", [STAGES, WORDS], ids=["stages", "words"])
def test_every_target_compiles_the_functions(tmp_path, source, target):
    assert compiled(tmp_path, source, target, ("vertex", "fragment"))
