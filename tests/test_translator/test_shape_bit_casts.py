"""``as_type`` between types of any two shapes of one size: every target gives the bits of the operand."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics.hub_types import type_from_name
from crosstl.translator.semantics.shape_bit_casts import SHAPE_CASTS, shape_cast_name
from tests.test_translator.test_memory_views import _results

TYPES = {
    16: ("ushort", "short", "half", "uchar2", "char2"),
    32: ("uint", "int", "float", "ushort2", "short2", "half2", "uchar4", "char4"),
    64: "ulong long uint2 int2 float2 ushort4 short4 half4".split(),
    128: ("ulong2", "uint4", "float4"),
}
WORD = {16: "ushort", 32: "uint", 64: "uint2", 128: "uint4"}
FORMATS = {
    "ushort": "H",
    "short": "h",
    "half": "e",
    "uchar": "B",
    "char": "b",
    "uint": "I",
    "int": "i",
    "float": "f",
    "ulong": "Q",
    "long": "q",
}
# Each 16 bits is a normal half, and each word a normal float.
WORDS = [0x40F03C01, 0x4131BE82, 0xC2C8B580, 0x7A31D391]
TARGETS = ["vulkan", "wgsl", "slang", "opengl", "directx"]
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _lanes(name):
    return int(name[-1]) if name[-1].isdigit() else 1


def _component(value, lanes, lane):
    return value if lanes == 1 else f"{value}.{'xyzw'[lane]}"


def _kernel(size):
    """A kernel that casts between each two types of ``size`` bits, and the words it has to write."""
    data = struct.pack("<4I", *WORDS)[: size // 8]
    lines, expected = [], []

    def write(expression, value):
        lines.append(f"o[{len(expected)}] = {expression};")
        expected.append(value & 0xFFFFFFFF)

    given = {16: "ushort(i[0] & 65535u)", 32: "i[0]", 64: "uint2(i[0], i[1])"}
    lines.append(
        f"{WORD[size]} w = {given.get(size, 'uint4(i[0], i[1], i[2], i[3])')};"
    )
    for source in TYPES[size]:
        for target in TYPES[size]:
            if source == target:
                continue
            value = "w" if source == WORD[size] else f"as_type<{source}>(w)"
            back = "y" if target == WORD[size] else f"as_type<{WORD[size]}>(y)"
            lines.append(
                f"{{ {source} x = {value}; {target} y = as_type<{target}>(x); {WORD[size]} z = {back};"
            )
            for lane in range(_lanes(WORD[size])):
                word = _component("z", _lanes(WORD[size]), lane)
                write(f"uint({word})", WORDS[lane] & ((1 << min(size, 32)) - 1))
            lanes, scalar = _lanes(target), target.rstrip("24")
            letter = FORMATS[scalar]
            numbers = struct.unpack(f"<{lanes}{letter}", data)
            for lane, number in enumerate(numbers):
                part = _component("y", lanes, lane)
                if letter in "ef":
                    bits = struct.unpack("<I", struct.pack("<f", number))[0]
                    write(f"as_type<uint>(float({part}))", bits)
                elif letter in "qQ":
                    write(f"uint(ulong({part}) >> 32)", number >> 32)
                else:
                    write(f"uint({part})", number)
            lines.append("}")
    body = "\n".join(lines)
    kernel = f"kernel void run(device uint* i [[buffer(0)]], device uint* o [[buffer(1)]]) {{\n{body}\n}}\n"
    return HEADER + kernel, expected


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("size", sorted(TYPES))
def test_every_pair_gives_the_bits_of_the_operand(tmp_path, size, target):
    source, expected = _kernel(size)
    buffers = [WORDS, [0] * len(expected)]
    _, words = _results(tmp_path, target, source, ".metal", buffers)
    assert words == expected


@pytest.mark.parametrize("target", [*TARGETS, "cuda", "metal"])
def test_casts_of_buffer_elements_translate(tmp_path, target):
    path = tmp_path / "casts.metal"
    path.write_text(
        HEADER
        + "kernel void run(device uint* o [[buffer(0)]], device half4* h [[buffer(1)]]) {\n"
        "    o[0] = as_type<uint>(h[0].xy); o[1] = as_type<uint2>(h[1]).y;\n"
        "    o[2] = as_type<uchar4>(o[3]).w; o[4] = as_type<uint>(as_type<half2>(o[5]));\n}\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target != "vulkan":  # Its names may be numbers.
        assert ("cgl_rule_bits_" in code) == (target not in ("metal", "slang"))


def test_the_table_has_every_pair_of_one_size():
    for names in TYPES.values():
        for source in map(type_from_name, names):
            for target in map(type_from_name, names):
                name = shape_cast_name(source, target)
                assert (name in SHAPE_CASTS) == (source != target)
