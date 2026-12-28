"""GLSL's 8- and 16-bit integers: mixed arithmetic, and buffer blocks that hold them, run on Vulkan."""

import itertools
import struct

import pytest

import crosstl

from .test_memory_views import _results

TARGETS = ["vulkan", "opengl", "directx", "slang", "wgsl"]
HEAD = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
layout(local_size_x = 1) in;
"""
RANGES = {"int8_t": (8, True), "uint8_t": (8, False), "int16_t": (16, True)}
RANGES["uint16_t"] = (16, False)
OPERATORS = ["+", "*", "/", "%", "&", ">>", "<", "=="]


def _wrap(value, name):
    bits, signed = RANGES[name]
    value &= (1 << bits) - 1
    return value - (1 << bits) if signed and value >> (bits - 1) else value


def _expected(operator, left, left_type, right, right_type):
    if operator == ">>":
        return _wrap(left >> right, left_type)
    common = max(left_type, right_type, key=lambda name: (RANGES[name][0], name[0]))
    left, right = _wrap(left, common), _wrap(right, common)
    if operator == "/":
        return int(left / right)
    result = {
        "+": lambda: _wrap(left + right, common),
        "*": lambda: _wrap(left * right, common),
        "%": lambda: left % right,
        "&": lambda: left & right,
        "<": lambda: int(left < right),
        "==": lambda: int(left == right),
    }
    return result[operator]()


def _signed(words):
    return list(
        struct.unpack(f"<{len(words)}i", struct.pack(f"<{len(words)}I", *words))
    )


@pytest.mark.parametrize("target", TARGETS)
def test_mixed_narrow_integers_meet_at_glsl_s_common_type(tmp_path, target):
    values = {"int8_t": -107, "uint8_t": 149, "int16_t": -107, "uint16_t": 65429}
    lines, expected = [], []
    for left, right in itertools.permutations(RANGES, 2):
        for operator in OPERATORS:
            divides = operator in ("%", ">>")
            if operator == "%" and values[left] < 0:
                # GLSL leaves ``%`` of a negative operand undefined.
                continue
            b = "s" + right if divides else "v" + right
            lines.append(f"b[{len(lines)}] = int(v{left} {operator} {b});")
            expected.append(
                _expected(
                    operator, values[left], left, 3 if divides else values[right], right
                )
            )
    declared = "".join(
        f"    {name} v{name} = {name}(a[{index}]);\n    {name} s{name} = {name}(a[4]);\n"
        for index, name in enumerate(RANGES)
    )
    source = (
        HEAD
        + "layout(set = 0, binding = 0) buffer A { int a[]; };\n"
        + "layout(set = 0, binding = 1) buffer B { int b[]; };\n"
        + "void main() {\n"
        + declared
        + "\n".join(f"    {line}" for line in lines)
        + "\n}\n"
    )
    inputs = [*(value & 0xFFFFFFFF for value in values.values()), 3]
    result = _results(tmp_path, target, source, ".comp", [inputs, [0] * len(lines)])
    assert _signed(result[1]) == expected


def test_operands_whose_types_come_from_members_and_functions(tmp_path):
    path = tmp_path / "shader.comp"
    path.write_text(HEAD + """
layout(set = 0, binding = 0) buffer A { i8vec4 q; int8_t k; i16vec2 v[]; };
layout(set = 0, binding = 1) buffer B { int b[]; };
void main() {
    b[0] = k + q.z;
    b[1] = q[1] + k;
    b[2] = v[1].x + k;
    b[3] = max(k, q.x) * k;
    b[4] = i8vec2(k).y + k;
}
""")
    crossgl = crosstl.translate(str(path), "cgl", format_output=False)
    for text in (
        "int8_t((uint(a.k) + uint(a.q.z)))",
        "int8_t((uint(a.q[1]) + uint(a.k)))",
        "int16_t((uint(a.v[1].x) + uint(int16_t(a.k))))",
        "int8_t((uint(max(a.k, a.q.x)) * uint(a.k)))",
        "int8_t((uint(i8vec2(a.k).y) + uint(a.k)))",
    ):
        assert text in crossgl


BLOCK = HEAD + """
struct Record { uint8_t x; i8vec2 y; int z; };
layout(set = 0, binding = 0) buffer A { uint n; i8vec3 w; i8vec4 q; int8_t a[]; };
layout(set = 0, binding = 1) buffer B { int b[]; };
layout(set = 0, binding = 2) buffer C { uint8_t k[3]; Record r[]; };
void main() {
    uint i = n;
    b[0] = int(a[3]) + int(k[1]) + int(w.y) + int(r[1].y.x);
    a[1] = int8_t(b[1]);
    w = i8vec3(1, 2, 3);
    q.yw = i8vec2(7, 8);
    q[i] += int8_t(100);
    r[1].y = i8vec2(4, -5);
    r[0].x = uint8_t(9);
    a[2] += int8_t(3);
}
"""


def _bytes(words):
    return list(struct.pack(f"<{len(words)}I", *words))


def test_slang_reads_and_writes_blocks_of_bytes(tmp_path):
    first = list(range(100, 116))
    first[:4] = [2, 0, 0, 0]
    third = list(range(200, 220))
    packed = [
        list(struct.unpack(f"<{len(data) // 4}I", bytes(data)))
        for data in (first, struct.pack("<2i", 0, -3), third)
    ]
    result = _results(tmp_path, "slang", BLOCK, ".comp", packed)

    def signed(byte):
        return _wrap(byte, "int8_t")

    expected = signed(first[15]) + third[1] + signed(first[5]) + signed(third[14])
    assert _signed(result[1])[0] == expected
    first[13] = 0xFD
    first[4:7] = [1, 2, 3]
    first[9], first[11] = 7, 8
    first[10] = (first[10] + 100) & 0xFF
    first[14] += 3
    third[14:16] = [4, 251]
    third[4] = 9
    assert _bytes(result[0]) == first
    assert _bytes(result[2]) == third
