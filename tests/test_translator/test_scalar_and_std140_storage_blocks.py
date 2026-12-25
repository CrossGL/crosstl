"""Storage blocks with scalar or std140 layout, from GLSL and from SPIR-V, read and written at their own bytes."""

import shutil
import struct
import subprocess

import pytest

from tests.test_translator.test_memory_views import _results

HEAD = """#version 460
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = 1) in;
struct Item { float weight; vec3 at; };
"""
MIXED = HEAD + """
layout(LAYOUT, binding = 0) buffer Block {
    float first;
    vec3 place;
    float small[3];
    Item items[2];
    mat3 turn;
    uint count;
    vec2 tail[];
} block;
layout(std430, binding = 1) buffer Out { float result[]; };
void main() {
    result[0] = block.first;
    result[1] = block.place.y;
    result[2] = block.small[2];
    result[3] = block.items[1].at.z;
    result[4] = block.turn[2].x;
    result[5] = float(block.count);
    result[6] = block.tail[1].y;
    result[7] = float(block.tail.length());
    block.small[1] = -1.0;
    block.items[1].weight = -2.0;
    block.tail[0] = vec2(-3.0, -4.0);
}
"""
ELEMENTS = HEAD + """
layout(LAYOUT, binding = 0) buffer Block { TYPE items[]; } block;
layout(std430, binding = 1) buffer Out { float result[]; };
void main() {
    result[0] = block.items[2]READ;
    result[1] = float(block.items.length());
    block.items[1]READ = -1.0;
}
"""
# Byte offsets of what MIXED reads, then of what it writes, then of the tail.
OFFSETS = {
    "scalar": ([0, 8, 24, 56, 84, 96, 112], [20, 44, 100, 104], 100, 8),
    "std140": ([0, 20, 64, 136, 176, 192, 228], [48, 112, 208, 212], 208, 16),
}
TARGETS = ["vulkan", "opengl", "directx", "slang", "wgsl"]
WORDS = 72


def _source(tmp_path, text, form):
    """``text`` and its suffix, or the SPIR-V that glslang makes of it."""
    if form == "glsl":
        return text, ".comp"
    if not (shutil.which("glslangValidator") and shutil.which("spirv-dis")):
        pytest.skip("glslangValidator or spirv-dis is not installed")
    shader, binary = tmp_path / "in.comp", tmp_path / "in.spv"
    shader.write_text(text)
    command = ["glslangValidator", "-V", "--target-env", "vulkan1.2"]
    subprocess.run([*command, str(shader), "-o", str(binary)], check=True)
    listing = subprocess.run(
        ["spirv-dis", str(binary)], check=True, capture_output=True, text=True
    )
    return listing.stdout, ".spvasm"


def _as_float(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def _run(tmp_path, text, form, target):
    source, suffix = _source(tmp_path, text, form)
    words = [struct.unpack("<I", struct.pack("<f", index))[0] for index in range(WORDS)]
    folder = tmp_path / "run"
    folder.mkdir()
    block, result = _results(folder, target, source, suffix, [words, [0] * 8])
    return [_as_float(word) for word in block], [_as_float(word) for word in result]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", ["glsl", "spirv"])
@pytest.mark.parametrize("layout", ["scalar", "std140"])
def test_a_block_of_mixed_members(tmp_path, layout, form, target):
    reads, writes, tail, stride = OFFSETS[layout]
    block, result = _run(tmp_path, MIXED.replace("LAYOUT", layout), form, target)
    expected = [offset / 4 for offset in reads]
    # The count is an unsigned integer that holds the bits of a float.
    count = struct.unpack("<I", struct.pack("<f", expected[5]))[0]
    expected[5] = _as_float(struct.unpack("<I", struct.pack("<f", float(count)))[0])
    assert result == [*expected, (WORDS * 4 - tail) // stride]
    changed = dict(zip((offset // 4 for offset in writes), (-1.0, -2.0, -3.0, -4.0)))
    assert block == [changed.get(index, float(index)) for index in range(WORDS)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", ["glsl", "spirv"])
@pytest.mark.parametrize(
    "layout,element,read,stride,offset",
    [
        ("scalar", "vec3", ".y", 12, 4),
        ("scalar", "Item", ".at.y", 16, 8),
        ("scalar", "mat3", "[1].y", 36, 16),
        ("std140", "float", "", 16, 0),
        ("std140", "vec2", ".y", 16, 4),
        ("std140", "Item", ".at.y", 32, 20),
    ],
)
def test_a_block_that_is_an_array(
    tmp_path, layout, element, read, stride, offset, form, target
):
    if target == "directx" and stride in (12, 36):
        pytest.skip(
            "DXC's SPIR-V output pads these elements as std430 does, D3D12 does not"
        )
    text = ELEMENTS.replace("LAYOUT", layout).replace("TYPE", element)
    block, result = _run(tmp_path, text.replace("READ", read), form, target)
    assert result[:2] == [(2 * stride + offset) / 4, WORDS * 4 // stride]
    changed = (stride + offset) // 4
    assert block == [-1.0 if i == changed else float(i) for i in range(WORDS)]
