"""``float32_t``, ``i32vec2`` and the other sized names of types that CrossGL knows by a shorter one."""

import struct

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : enable
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { float32_t outp[]; };
layout(std430, binding = 1) readonly buffer I { i32vec2 pairs[]; } values;
layout(std430, binding = 2) readonly buffer H { float16_t halves[]; } narrow;
float32_t total(f32vec3 v) { return v.x + v.y + v.z; }
void main() {
    int32_t first = values.pairs[1].x;
    uint32_t second = uint32_t(values.pairs[1].y);
    f32mat2 m = f32mat2(1.0, 2.0, 3.0, 4.0);
    u32vec2 w = u32vec2(second, 2u);
    outp[0] = float32_t(first) + float32_t(w.x * w.y);
    outp[1] = total(f32vec3(m * f32vec2(1.0, 1.0), 0.5));
    outp[2] = float32_t(narrow.halves[0]);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl", "slang"])
def test_sized_names_are_the_usual_types(tmp_path, target):
    # WGSL reads a buffer of halves as floats, which its manifest tells the host.
    half = struct.unpack("<I", struct.pack("<f", 1.5))[0]
    if target in ("directx", "slang"):
        half = 0x3E00
    buffers = [[0] * 4, [1, 2, 2**32 - 3, 5], [half] * 4]
    outp, _, _ = _results(tmp_path, target, SOURCE, ".comp", buffers)
    values = struct.unpack("<4f", struct.pack("<4I", *outp))
    assert values[:3] == (7.0, 10.5, 1.5)
