"""Subgroup shifts whose vacant lanes take a second value, in both directions and on every target."""

import re

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics import WaveRotationUnsupportedError
from crosstl.translator.semantics.subgroup_fills import lower_subgroup_fills

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = CALL;
}
"""


def translate(tmp_path, target, call):
    path = tmp_path / "k.metal"
    path.write_text(METAL.replace("CALL", call))
    return re.sub(r"\s+", " ", crosstl.translate(str(path), backend=target))


@pytest.mark.parametrize("arguments", ["ushort(3)", "ushort(1), ushort(4)"])
def test_metal_keeps_the_shift_down(tmp_path, arguments):
    text = translate(
        tmp_path, "metal", f"simd_shuffle_and_fill_down(o[i], 1.0f, {arguments})"
    )
    assert text.count("simd_shuffle_and_fill_down(") == 1


def test_crossgl_names_the_shift_down(tmp_path):
    text = translate(
        tmp_path, "cgl", "simd_shuffle_and_fill_down(o[i], 1.0f, ushort(3))"
    )
    assert text.count("WaveShuffleAndFillDown(") == 1


@pytest.mark.parametrize(
    ("target", "width"),
    [
        ("directx", "WaveGetLaneCount()"),
        ("opengl", "gl_SubgroupSize"),
        ("slang", "WaveGetLaneCount()"),
    ],
)
def test_a_shift_down_is_the_shift_up_of_the_exchanged_values(tmp_path, target, width):
    text = translate(
        tmp_path, target, "simd_shuffle_and_fill_down(o[i], 1.0f, ushort(3))"
    )
    assert re.search(r"[sS]huffle_?[aA]nd_?[fF]ill_?[uU]p\w*\( ?1\.0f?, ", text)
    assert re.search(re.escape(width) + r" - ", text)


@pytest.mark.parametrize("target", ["wgsl", "cuda", "hip", "mojo"])
@pytest.mark.parametrize("direction", ["up", "down"])
def test_segments_read_both_candidate_lanes(tmp_path, target, direction):
    text = translate(
        tmp_path,
        target,
        f"simd_shuffle_and_fill_{direction}(o[i], 1.0f, ushort(1), ushort(4))",
    )
    assert f"crossgl_WaveShuffleAndFill{direction.title()}_float" in text


@pytest.mark.parametrize("direction", ["up", "down"])
def test_spirv_reads_both_candidate_lanes_of_a_segment(tmp_path, direction):
    text = translate(
        tmp_path,
        "vulkan",
        f"simd_shuffle_and_fill_{direction}(o[i], 1.0f, ushort(1), ushort(4))",
    )
    assert text.count("OpGroupNonUniformShuffle ") == 2


def test_spirv_reads_the_fill_of_the_highest_lanes(tmp_path):
    text = translate(
        tmp_path, "vulkan", "simd_shuffle_and_fill_up(o[i], o[i] + 1.0f, ushort(1))"
    )
    fill = re.search(
        r"(%\d+) = OpGroupNonUniformShuffleDown %\w+ %\w+ %\d+ (%\d+)", text
    )
    assert fill
    assert re.search(rf"{fill.group(2)} = OpISub ", text)
    assert re.search(rf"OpSelect %\w+ %\d+ %\d+ {fill.group(1)}\b", text)


def test_a_segment_width_with_an_effect_is_read_once():
    program = parse("""shader s { compute { RWStructuredBuffer<float> o @buffer(0);
        void k(uvec3 id @gl_GlobalInvocationID) {
            uint n = 3u;
            o[id.x] = WaveShuffleAndFillDown(o[id.x], 1.0, 1u, ++n);
        } } }""")
    lower_subgroup_fills(program, "directx")
    names = [
        getattr(node.function, "name", node.function)
        for node in program.walk()
        if type(node).__name__ == "FunctionCallNode"
    ]
    assert "crossgl_WaveShuffleAndFillDown_float" in names


def test_wrong_arguments_are_refused():
    program = parse("""shader s { compute { RWStructuredBuffer<float> o @buffer(0);
        void k(uvec3 id @gl_GlobalInvocationID) {
            o[id.x] = WaveShuffleAndFillDown(o[id.x], 1.0);
        } } }""")
    with pytest.raises(WaveRotationUnsupportedError, match="segment width"):
        lower_subgroup_fills(program, "directx")


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
def test_reinterpreted_operands_have_a_type(tmp_path, target):
    text = translate(
        tmp_path,
        target,
        "as_type<float>(simd_shuffle_rotate_down(as_type<int>(o[i]), ushort(1)))",
    )
    assert "crossgl_WaveRotate_int" in text
