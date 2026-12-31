"""Resolve the GLSL overload before a target widens the argument to float or uint."""

import pytest

from crosstl.translator.semantics.bit_reinterpretations import glsl_bit_reinterpretation
from tests.kernel_value_helpers import kernel_values

MIXED = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint words[]; };
struct Config { uint v; };
uint halfBitsToUint16(Config c) { return c.v; }
uint halfBitsToUint16(float x) { return 13u; }
int16_t halfBitsToInt16(float16_t x) { return int16_t(-7); }
uint pack32(uint x) { return x ^ 5u; }
uint unpack16(float x) { return 9u; }
void main() {
    float16_t value = uint16BitsToHalf(uint16_t(words[0]));
    words[1] = halfBitsToUint16(float(value));
    words[2] = uint(halfBitsToUint16(value));
    words[3] = uint(int(halfBitsToInt16(value)));
    words[4] = pack32(words[0]);
    words[5] = pack32(unpack16(words[0]));
    words[6] = unpack16(0.0);
    words[7] = pack32(halfBitsToUint16(f16vec2(value, value)));
    words[8] = halfBitsToUint16(Config(99u));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang", "wgsl"])
def test_user_overloads_and_builtin_casts_share_a_name(tmp_path, target):
    # The low 16 bits encode 1.25. The explicit float call invokes the user
    # overload, while the scalar and vector half calls reinterpret the bits.
    word, guard = 0x48A83D00, 0xDECAFBAD
    (out,) = kernel_values(
        tmp_path, MIXED, target, [("I", [word] + [guard] * 9)], 1, suffix=".comp"
    )
    assert out == [
        word,
        13,
        0x3D00,
        0xFFFFFFF9,
        word ^ 5,
        word,
        9,
        0x3D003D00,
        99,
        guard,
    ]


def test_crossgl_keeps_its_own_function_when_the_argument_can_widen(tmp_path):
    source = """shader main {
        buffer uint* words;
        uint halfBitsToUint16(float x) { return 21u; }
        compute {
            layout(local_size_x = 1) in;
            void main() {
                half value = half(1.25);
                words[0] = halfBitsToUint16(value);
            }
        }
    }"""
    (out,) = kernel_values(tmp_path, source, "vulkan", [("I", [0])], 1, suffix=".cgl")
    assert out == [21]


@pytest.mark.parametrize(
    "name, operand, expected",
    [
        ("halfBitsToUint16", "half", "float16BitsToUint16"),
        ("float16BitsToUint16", "half", "float16BitsToUint16"),
        ("halfBitsToUint16", "float", None),
        ("halfBitsToUint16", None, None),
        ("halfBitsToUint", "half", None),
        ("pack48", "uint", None),
    ],
)
def test_only_registered_glsl_signatures_select_a_builtin(name, operand, expected):
    assert glsl_bit_reinterpretation(name, operand) == expected
