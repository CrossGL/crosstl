"""Vector views that gather consecutive narrow storage elements as lanes."""

import struct

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import (
    PointerReinterpretationError,
    same_scalar_lane_view,
    scalar_storage_layout,
)
from tests.test_translator.test_memory_views import _results
from tests.test_translator.test_metal_builtin_ownership import _compile

HEADER = """#include <metal_stdlib>
using namespace metal;
"""


def _gather_source(scalar, view, conversion="float4"):
    """MLX's dot-product read: a vector view of four consecutive elements."""
    return HEADER + f"""kernel void gather(const device {scalar}* values [[buffer(0)]],
                   device float* results [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {{
    float4 lanes = {conversion}(*reinterpret_cast<const device {view}*>(
        values + tid * 4u));
    results[tid] = lanes.x + lanes.y * 2.0f + lanes.z * 4.0f + lanes.w * 8.0f;
}}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "gather.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize(
    "spelling,component,lanes",
    [
        ("f16vec4", "float16", 4),
        ("bfloat16vec2", "bfloat16", 2),
        ("half3", "half", 3),
        ("i8vec4", "int8", 4),
        ("u16vec2", "uint16", 2),
    ],
)
def test_lane_view_spellings_resolve_to_the_source_scalar(spelling, component, lanes):
    layout = scalar_storage_layout(component)
    assert same_scalar_lane_view(spelling, layout) == (
        lanes,
        {"half": "half"}.get(component, component),
    )


@pytest.mark.parametrize(
    "spelling,source",
    [
        ("f16vec4", "bfloat16"),
        ("vec4", "float16"),
        ("ivec4", "int8"),
        ("half8", "half"),
        ("f16vec1", "half"),
    ],
)
def test_lane_views_require_the_same_scalar(spelling, source):
    assert same_scalar_lane_view(spelling, scalar_storage_layout(source)) is None


@pytest.mark.parametrize(
    "scalar,view",
    [
        ("half", "metal::vec<half, 4>"),
        ("half", "half4"),
        ("bfloat16_t", "metal::vec<bfloat16_t, 4>"),
        ("bfloat", "bfloat4"),
    ],
)
def test_opengl_gathers_widened_narrow_lanes(tmp_path, scalar, view):
    generated = _translate(tmp_path, _gather_source(scalar, view), "opengl")
    # Widened storage holds one logical value per array element; the view must
    # not reinterpret the bits of those binary32 words.
    assert "readonly buffer valuesBuffer { float values[]; };" in generated
    assert "floatBitsToUint(values" not in generated
    assert "uintBitsToFloat" not in generated
    for lane in range(1, 4):
        assert f"+ {lane * 2})) / 2)]" in generated
    _compile(generated, "opengl", tmp_path)


def test_opengl_gathers_byte_lanes(tmp_path):
    source = HEADER + """kernel void gather(const device char* values [[buffer(0)]],
                   device int* results [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {
    int4 lanes = int4(*reinterpret_cast<const device char4*>(values + tid * 4u));
    results[tid] = lanes.x + lanes.y + lanes.z + lanes.w;
}
"""
    generated = _translate(tmp_path, source, "opengl")
    assert "bitfieldExtract" not in generated
    assert "ivec4(values[int(" in generated
    _compile(generated, "opengl", tmp_path)


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_lane_views_write_the_scalars_of_the_buffer(tmp_path, target):
    source = HEADER + """kernel void scatter(device half* values [[buffer(0)]],
                    uint tid [[thread_position_in_grid]]) {
    *reinterpret_cast<device half4*>(values + 2u + tid * 4u) = half4(1.0h, 2.0h, 3.0h, -4.0h);
}
"""
    before = [0x11112222, 0x33334444, 0x55556666, 0x77778888]
    if target == "opengl":  # GLSL output gives each half of a buffer 32 bits.
        before = list(struct.unpack("<8I", struct.pack("<8f", *range(8))))
    (after,) = _results(tmp_path, target, source, ".metal", [before])
    if target == "opengl":
        written = struct.unpack("<8f", struct.pack("<8I", *after))
        assert written == (0.0, 1.0, 1.0, 2.0, 3.0, -4.0, 6.0, 7.0)
    else:
        assert after == [before[0], 0x40003C00, 0xC4004200, before[3]]


def test_directx_gathers_binary16_lanes(tmp_path):
    generated = _translate(
        tmp_path, _gather_source("half", "metal::vec<half, 4>"), "directx"
    )
    assert "StructuredBuffer<uint16_t> values" in generated
    assert generated.count("asfloat16(values[uint(") == 4
    _compile(generated, "directx", tmp_path)


@pytest.mark.parametrize("alias", ["half", "float16"])
def test_directx_gathers_binary16_lanes_through_typedef_pointer_arrays(tmp_path, alias):
    # Pointers kept in an array declared through a typedef of half: each
    # element's vector view gathers four binary16 lanes of the buffer.
    source = HEADER + f"""typedef half element_t;
typedef {"half" if alias == "half" else "element_t"} {alias}_alias_t;

kernel void gather(const device half* values [[buffer(0)]],
                   device float* results [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {{
    const device {alias}_alias_t* rows[2];
    for (int row = 0; row < 2; row++) {{
        rows[row] = values + (tid * 2u + uint(row)) * 8u;
    }}
    float total = 0.0f;
    for (int row = 0; row < 2; row++) {{
        const device vec<{alias}_alias_t, 4>* lanes =
            (const device vec<{alias}_alias_t, 4>*)(rows[row] + 4);
        total += dot(float4(lanes[0]), float4(1.0f, 2.0f, 4.0f, 8.0f));
    }}
    results[tid] = total;
}}
"""
    generated = _translate(tmp_path, source, "directx")
    assert "StructuredBuffer<uint16_t> values" in generated
    assert "rows_offsets" in generated
    assert generated.count("asfloat16(values[uint(") == 4
    _compile(generated, "directx", tmp_path)


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_views_of_local_pointers_read_the_scalars_of_the_buffer(tmp_path, target):
    source = HEADER + """kernel void gather(const device half* values [[buffer(0)]],
                   device float* results [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {
    const device half* row = values + 1u;
    row += 1u;
    row = row + 1u;
    const device half4* lanes = (const device half4*)(row + 1u);
    results[tid] = dot(float4(lanes[0]), float4(1.0f, 2.0f, 4.0f, 8.0f));
}
"""
    values = [9.0, 9.0, 9.0, 9.0, 1.0, 2.0, 3.0, 4.0]
    # GLSL output binds a half buffer as 32-bit floats.
    packed = struct.pack("<8f" if target == "opengl" else "<8e", *values)
    words = list(struct.unpack(f"<{len(packed) // 4}I", packed))
    _values, results = _results(tmp_path, target, source, ".metal", [words, [0]])
    assert results == [0x42440000]  # 1 + 2 * 2 + 4 * 3 + 8 * 4


def test_crossgl_float_scalars_have_storage_layouts():
    assert scalar_storage_layout("f16") == scalar_storage_layout("half")


def test_directx_decodes_bfloat16_lanes_exactly(tmp_path):
    generated = _translate(
        tmp_path, _gather_source("bfloat16_t", "metal::vec<bfloat16_t, 4>"), "directx"
    )
    assert "float4 __crossgl_bfloat16_to_float(uint4 value)" in generated
    assert "__crossgl_bfloat16_to_float(uint4(uint4(values[uint(" in generated
    # A numeric uint4-to-float4 conversion would read the payload as integers.
    assert "__crossgl_uint_to_float4" not in generated
    _compile(generated, "directx", tmp_path)


def test_directx_rejects_unconverted_bfloat16_lane_views(tmp_path):
    source = (
        HEADER + """kernel void gather(const device bfloat16_t* values [[buffer(0)]],
                   device float* results [[buffer(1)]],
                   uint tid [[thread_position_in_grid]]) {
    vec<bfloat16_t, 4> lanes = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(
        values + tid * 4u);
    results[tid] = float(lanes.x);
}
"""
    )
    with pytest.raises(PointerReinterpretationError) as raised:
        _translate(tmp_path, source, "directx")
    assert raised.value.reason == "bfloat16-vector-view-requires-float-conversion"


def test_metal_keeps_unnamed_vector_pointee_views(tmp_path):
    generated = _translate(
        tmp_path, _gather_source("float", "metal::vec<float, 4>"), "metal"
    )
    # Compare without whitespace: clang-format (when installed) rewrites
    # ``float4*`` as ``float4 *`` and may wrap the cast across lines.
    compact = "".join(generated.split())
    assert "reinterpret_cast<constdevicefloat4*>(values+tid*4u)" in compact
    _compile(generated, "metal", tmp_path)
