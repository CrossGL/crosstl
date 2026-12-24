"""Metal runtime objects as receivers, their enumerators, and const pointers to writable buffers."""

import pytest

import crosstl
from crosstl.translator.semantics import MetalRuntimeTypeUnsupportedError

RATE_MAP = """
#include <metal_stdlib>
using namespace metal;
struct Scale {
    float factor;
    template <typename T> T apply(T value) const { return value * factor; }
};
struct Varyings { float4 position [[position]]; };
fragment float4 shade(Varyings in [[stage_in]],
                      constant rasterization_rate_map_data& rates [[buffer(0)]]) {
    Scale scale;
    scale.factor = 2.0f;
    %srasterization_rate_map_decoder decoder(rates);
    float2 screen = decoder.map_physical_to_screen_coordinates(in.position.xy);
    return float4(screen, scale.apply(1.0f), 1.0f);
}
"""

COMMANDS = """
#include <metal_stdlib>
using namespace metal;
struct Commands { command_buffer buffer [[id(0)]]; };
kernel void encode(uint index [[thread_position_in_grid]],
                   device uint* indices [[buffer(0)]],
                   device Commands* commands [[buffer(1)]]) {
    render_command command(commands->buffer, index);
    command.draw_primitives(primitive_type::triangle, 0u, 3u, 1u, index);
    command.draw_indexed_primitives(metal::primitive_type::line_strip, 3u,
                                    indices, 1u, 0u, index);
}
"""

COUNTER = """
#include <metal_stdlib>
using namespace metal;
kernel void append(uint index [[thread_position_in_grid]],
                   device atomic_uint* const count [[buffer(0)]],
                   const device uint* const values [[buffer(1)]],
                   device uint* const output [[buffer(2)]]) {
    uint slot = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    output[slot] = values[index];
}
"""


def translate(source, target, tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("qualifier", ["", "metal::"])
def test_rate_map_decoder_beside_a_template_method(qualifier, tmp_path):
    generated = translate(RATE_MAP % qualifier, "metal", tmp_path)

    assert "decoder.map_physical_to_screen_coordinates(in_.position.xy)" in generated
    assert "Scale__apply__float(scale, 1.0)" in generated


def test_a_structure_named_like_a_runtime_type_keeps_its_methods(tmp_path):
    source = """
    #include <metal_stdlib>
    struct render_command {
        float weight;
        template <typename T> T scaled(T value) const { return value * weight; }
    };
    kernel void run(device float* output [[buffer(0)]]) {
        render_command command;
        command.weight = 2.0f;
        output[0] = command.scaled(3.0f);
    }
    """
    generated = translate(source, "opengl", tmp_path)

    assert "_float(command, 3.0)" in generated


def test_command_enumerators_keep_their_scope(tmp_path):
    generated = translate(COMMANDS, "metal", tmp_path)

    assert "draw_primitives(primitive_type::triangle, 0u" in generated
    assert "draw_indexed_primitives(primitive_type::line_strip, 3u" in generated


def test_command_enumerators_survive_crossgl(tmp_path):
    crossgl = translate(COMMANDS, "cgl", tmp_path)
    path = tmp_path / "shader.cgl"
    path.write_text(crossgl)
    generated = crosstl.translate(str(path), backend="metal", format_output=False)

    assert "draw_primitives(primitive_type::triangle, 0u" in generated


def test_commands_are_refused_elsewhere(tmp_path):
    with pytest.raises(MetalRuntimeTypeUnsupportedError):
        translate(COMMANDS, "directx", tmp_path)


@pytest.mark.parametrize(
    ("target", "counter", "values"),
    [
        ("metal", "device uint* count [[buffer(0)]]", "const device uint* values"),
        (
            "directx",
            "RWStructuredBuffer<uint> count",
            "\nStructuredBuffer<uint> values",
        ),
    ],
)
def test_const_pointers_to_writable_buffers_are_written(
    target, counter, values, tmp_path
):
    generated = translate(COUNTER, target, tmp_path)

    assert counter in generated
    assert values in generated


SIMD_ALIASES = """
#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
%s
struct Box {
    float3 low;
    void grow(Box other) { low = min(low, other.low); }
    void grow(%s point) { low = min(low, point); }
};
kernel void bound(device float4* output [[buffer(0)]]) {
    Box box;
    box.low = output[0].xyz;
    float3 point = output[1].xyz;
    box.grow(point);
    output[2] = float4(box.low, 1.0f);
}
"""


@pytest.mark.parametrize(
    "alias", ["simd::float3", "::simd::float3", "simd_float3", "vector_float3"]
)
def test_simd_library_aliases_select_a_method_overload(alias, tmp_path):
    generated = translate(SIMD_ALIASES % ("", alias), "metal", tmp_path)

    assert "Box__grow(box, point);" in generated
    assert "Box__grow(thread Box& self, float3 point)" in generated


def test_a_source_alias_named_like_a_simd_alias_stays_valid(tmp_path):
    source = SIMD_ALIASES % ("typedef float3 vector_float3;", "vector_float3")
    generated = translate(source, "metal", tmp_path)

    assert "float3 float3" not in generated
    assert "Box__grow(box, point);" in generated


@pytest.mark.parametrize(
    ("target", "declared"), [("metal", False), ("directx", True), ("opengl", True)]
)
def test_execution_ranges_are_library_structures(target, declared, tmp_path):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void reset(device MTLIndirectCommandBufferExecutionRange& range [[buffer(0)]],
                      constant uint& count [[buffer(1)]]) {
        range.location = 0;
        range.length = count;
    }
    """
    generated = translate(source, target, tmp_path)

    assert ("struct MTLIndirectCommandBufferExecutionRange" in generated) == declared
