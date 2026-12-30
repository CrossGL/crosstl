"""GLSL's 16-bit integers beside wider ones keep GLSL's types and values in every target.

GL_EXT_shader_explicit_arithmetic_types converts the operands of an operation, and of ``min``, ``max`` and ``clamp``, to
the wider type, and to the unsigned one of two equally wide types. The expected numbers are those of glslang's SPIR-V.
"""

import struct

import pytest

import crosstl
from crosstl.backend.GLSL.explicit_operand_types import (
    arithmetic_type,
    explicit_call_type,
    literal_type,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

HEAD = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { uint a[]; };
layout(std430, binding = 1) buffer O { uint o[]; };
void main() {
  int16_t i = int16_t(a[0]); uint16_t u = uint16_t(a[1]); int I = int(a[2]); uint U = a[3];
  i16vec2 W = i16vec2(i, 7s); u16vec2 Z = u16vec2(u, 7us);
"""
INPUTS = [65533, 65534, 0xFFFFFFFF, 3000000000]  # i = -3, u = 65534, I = -1
CASES = [
    # Operands of an ``int`` and a ``uint16_t`` meet as ``int``.
    ("min(i - 3, u)", -6),
    ("max(u, I)", 65534),
    ("clamp(u, i - 3, 70000)", 65534),
    ("clamp(i, 2us - 3, I)", -1),
    ("min(W.x - 1, Z.x)", -4),
    # A ``uint`` makes the others unsigned.
    ("min(i, 5u & u)", 4),
    ("max(i, 5u)", 4294967293),
    # Comparisons of 16-bit operations, whose operands the reader has to know.
    ("(u + 3us) == 1 ? 1 : 0", 1),
    ("(u + 3) == 65537 ? 1 : 0", 1),
    ("(W.x - (-1)) != (i ^ W.y) ? 1 : 0", 1),
    ("(i & W.y) == abs(5s) ? 1 : 0", 1),
    ("uint16_t(40000) == (u | uint16_t(1)) ? 1 : 0", 0),
    ("(U > 5u ? u : i) == 65534 ? 1 : 0", 1),
    # The extension has no unsigned ``abs`` and ``sign``, so these are of an ``int``.
    ("abs(u) - 65535", -1),
    ("sign(u) - 2", -1),
    ("abs(i)", 3),
    ("sign(W.x)", -1),
    # A suffix gives a literal 16 bits, which it keeps among the operands of a call.
    ("max(I, clamp(u, 1, 7us))", 7),
    ("max((I | i), clamp(u, 1, (u & 8us)))", 8),
    ("min(I, 7us)", -1),
    # A vector beside a wider literal or variable is widened too.
    ("(W + 40000).x", 39997),
    ("(Z + 40000).y", 40007),
    ("min(W, 40000).x", -3),
    ("(W * 2s).x", -6),
    ("(W & 40000).x", 40000),
    ("(-W).x", 3),
    # The type that the whole expression is stored in does not reach the comparison inside it.
    ("((i - 40000) > ((u <= Z.y) ? W.x : 3s)) ? (u ^ I) : Z.y", 7),
    ("(I > (U > 5u ? 3s : W.x)) ? 1 : 0", 0),
    # Counts of bits are ``int``.
    ("bitCount(U) < I ? 1 : 0", 0),
    ("findMSB(U & 0u) < 0 ? 1 : 0", 1),
    ("findLSB(U & 0u) / 2 + 5", 5),
]
SOURCE = (
    HEAD
    + "".join(
        f"  o[{index}] = uint({expression});\n"
        for index, (expression, _value) in enumerate(CASES)
    )
    + "}\n"
)
EXPECTED = [value & 0xFFFFFFFF for _expression, value in CASES]


def _buffers():
    return [("I", INPUTS), ("I", [77] * len(CASES))]


def test_the_expected_numbers_are_those_of_glslang(tmp_path):
    assert run_code(tmp_path, "glsl", SOURCE, _buffers(), 1)[1] == EXPECTED


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_mixed_operands_keep_their_values(tmp_path, target):
    values = kernel_values(
        tmp_path, SOURCE, target, _buffers(), 1, ".comp", target == "directx"
    )
    assert values[1] == EXPECTED


@pytest.mark.parametrize(
    "operands, result",
    [
        (("int16_t", "uint16_t"), "uint16_t"),
        (("int8_t", "uint16_t"), "uint16_t"),
        (("uint8_t", "int16_t"), "int16_t"),
        (("uint16_t", "int"), "int"),
        (("int16_t", "uint"), "uint"),
        (("uint", "int64_t"), "int64_t"),
        (("int16_t", "float16_t"), "float16_t"),
        (("float16_t", "float"), "float"),
        (("int", "float"), "float"),
        (("i16vec2", "int"), "ivec2"),
        (("f16vec3", "uint16_t"), "f16vec3"),
        (("u16vec2", "int16_t"), "u16vec2"),
        (("mat2", "float16_t"), None),
        (("int16_t", None), None),
    ],
)
def test_operands_meet_at_the_wider_type(operands, result):
    assert arithmetic_type(*operands) == result
    assert arithmetic_type(*reversed(operands)) == result


@pytest.mark.parametrize(
    "name, arguments, result",
    [
        ("min", ["int16_t", "int"], "int"),
        ("clamp", ["u16vec2", "uint16_t", "uint16_t"], "u16vec2"),
        ("mix", ["int16_t", "int16_t", "bool"], "int16_t"),
        ("mix", ["float16_t", "float16_t", "float16_t"], None),
        ("abs", ["uint16_t"], "int"),
        ("abs", ["i16vec2"], "i16vec2"),
        ("sign", ["u16vec3"], "ivec3"),
        ("bitCount", ["uint16_t"], "int16_t"),
        ("findMSB", ["uvec2"], "ivec2"),
        ("bitfieldReverse", ["uint16_t"], "uint16_t"),
        ("float16BitsToInt16", ["f16vec2"], "i16vec2"),
        ("unpackFloat2x16", ["uint"], "f16vec2"),
        ("packUint2x16", ["u16vec2"], "uint"),
        ("lessThan", ["i16vec2", "i16vec2"], "bvec2"),
        ("int16BitsToFloat16", [None], None),
    ],
)
def test_built_in_calls_have_the_types_of_the_extension(name, arguments, result):
    assert explicit_call_type(name, arguments) == result


@pytest.mark.parametrize(
    "literal, result",
    [
        ("3s", "int16_t"),
        ("0xffUS", "uint16_t"),
        ("7L", "int64_t"),
        ("7ul", "uint64_t"),
        ("0.5hf", "float16_t"),
        ("1e-3HF", "float16_t"),
        ("7", None),
        ("7u", None),
        ("0.5f", None),
    ],
)
def test_suffixes_give_literals_their_width(literal, result):
    assert literal_type(literal) == result


def test_an_operand_without_a_type_is_refused(tmp_path):
    path = tmp_path / "unknown.comp"
    path.write_text(HEAD + "  o[0] = uint(u + unknown(3));\n}\n")
    with pytest.raises(ValueError, match="cannot determine an operand type"):
        crosstl.translate(str(path), "cgl", format_output=False)


HALVES = HEAD.replace("buffer O { uint o[]; }", "buffer O { float o[]; }") + """
  float16_t h = float16_t(0.333), z = float16_t(I); f16vec2 H = f16vec2(h, 2.5hf);
  o[0] = U > 5u ? h : 0.1;
  o[1] = U < 5u ? h : 0.1;
  o[2] = 0.7 + abs(h);
  o[3] = (0.7 + H).x;
  o[4] = (H * 0.1).y;
  o[5] = sqrt(z * z) * 0.1;
  o[6] = 0.7 + abs(z);
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_a_literal_beside_a_half_stays_a_float(tmp_path, target):
    """HLSL would round the literal to a ``half`` in each of these."""
    half = struct.unpack("e", struct.pack("e", 0.333))[0]
    buffers = [("I", INPUTS), ("f", [0.0] * 7)]
    dx_layout = target == "directx"
    result = kernel_values(
        tmp_path, HALVES, target, buffers, 1, suffix=".comp", dx_layout=dx_layout
    )[1]
    expected = [half, 0.1, 0.7 + half, 0.7 + half, 0.25, 0.1, 1.7]
    assert result == pytest.approx(expected, rel=3e-7)
