"""``as_type<T>(v)`` between types of different shapes, written with shifts and GLSL's packing functions.

MSL, OpenCL C and Slang reinterpret any value as another type of the same size: ``as_type<uchar4>(word)``,
``as_type<ulong>(pair)``, ``as_type<uint>(half2(...))`` (MSL section 2.19). GLSL, HLSL, WGSL, SPIR-V output and the
other targets have functions for a few pairs of types only, and several hold 8- and 16-bit values in 32-bit
registers, whose bits are not the value's. :data:`SHAPE_CASTS` spells each pair as one expression over the operand
``v``: the operand's bits as 32-bit words, least significant lane first, and the result's lanes taken from those
words. :mod:`.bit_reinterpretations` makes helper functions of them.

:func:`keeps_shape_cast` names the pairs a target's generator writes itself.
"""

from __future__ import annotations

from .hub_types import HubType

__all__ = ["SHAPE_CASTS", "keeps_shape_cast", "shape_cast_name"]

_KINDS = ("u8", "i8", "u16", "i16", "f16", "u32", "i32", "f32", "u64", "i64", "f64")
_LANES = (1, 2, 4)
_VECTORS = {
    "u8": "u8vec",
    "i8": "i8vec",
    "u16": "u16vec",
    "i16": "i16vec",
    "f16": "f16vec",
    "u32": "uvec",
    "i32": "ivec",
    "f32": "vec",
    "u64": "u64vec",
    "i64": "i64vec",
    "f64": "dvec",
}
# Targets that write bit casts of any shape, once the type has their own name.
_WRITES_EVERY_CAST = frozenset({"metal", "slang", "mojo"})
_WRITES_WIDE_PAIRS = frozenset({"directx", "opengl", "vulkan"})
_COPIES_SCALARS = frozenset({"cuda", "hip"})
_WRITES_NARROW_SCALARS = frozenset({"directx", "opengl", "vulkan"})


def _lanes(count):
    return ["v"] if count == 1 else [f"v.{lane}" for lane in "xyzw"[:count]]


def _joined(parts, bits):
    """``parts``, unsigned values of ``bits`` bits each, as one 32-bit word."""
    shifted = [
        part if index == 0 else f"({part} << {index * bits}u)"
        for index, part in enumerate(parts)
    ]
    return " | ".join(shifted)


def _words(kind, count):
    """The bits of the operand ``v`` as expressions of 32-bit words; a value of 16 bits is the low half of one."""
    lanes = _lanes(count)
    bits = int(kind[1:])
    if kind == "f64":
        return [f"unpackDouble2x32({lane}).{half}" for lane in lanes for half in "xy"]
    if bits == 64:
        return [
            word
            for lane in lanes
            for word in (
                f"uint(uint64_t({lane}) & 4294967295ul)",
                f"uint(uint64_t({lane}) >> 32u)",
            )
        ]
    if kind == "f32":
        return [f"floatBitsToUint({lane})" for lane in lanes]
    if bits == 32:
        return [f"uint({lane})" for lane in lanes]
    if kind == "f16":
        pairs = [lanes[start : start + 2] for start in range(0, count, 2)]
        return [
            f"packHalf2x16(vec2(float({pair[0]}), {f'float({pair[1]})' if len(pair) > 1 else '0.0'}))"
            for pair in pairs
        ]
    mask = "" if kind[0] == "u" else f" & {(1 << bits) - 1}u"
    parts = [
        f"(uint(int({lane})){mask})" if mask else f"uint({lane})" for lane in lanes
    ]
    per_word = 32 // bits
    return [
        _joined(parts[start : start + per_word], bits)
        for start in range(0, count, per_word)
    ]


def _values(kind, count, words):
    """``count`` lanes of type ``kind`` read from ``words``."""
    bits = int(kind[1:])
    if kind == "f64":
        return [
            f"packDouble2x32(uvec2({words[2 * lane]}, {words[2 * lane + 1]}))"
            for lane in range(count)
        ]
    if bits == 64:
        values = [
            f"(uint64_t({words[2 * lane + 1]}) << 32u) | uint64_t({words[2 * lane]})"
            for lane in range(count)
        ]
        return values if kind == "u64" else [f"int64_t({value})" for value in values]
    if bits == 32:
        spelled = {"u32": "{}", "i32": "int({})", "f32": "uintBitsToFloat({})"}[kind]
        return [spelled.format(word) for word in words]
    if kind == "f16":
        return [
            f"float16_t(unpackHalf2x16({words[lane // 2]}).{'xy'[lane % 2]})"
            for lane in range(count)
        ]
    values = []
    for lane in range(count):
        word = words[lane * bits // 32]
        shift = lane * bits % 32
        if kind[0] == "u":
            shifted = f"(({word}) >> {shift}u)" if shift else f"({word})"
            values.append(f"uint{bits}_t({shifted} & {(1 << bits) - 1}u)")
        else:
            left = 32 - bits - shift
            shifted = f"(int({word}) << {left})" if left else f"int({word})"
            values.append(f"int{bits}_t({shifted} >> {32 - bits})")
    return values


def _expression(source, source_lanes, target, target_lanes):
    values = _values(target, target_lanes, _words(source, source_lanes))
    if target_lanes == 1:
        return values[0]
    return f"{_VECTORS[target]}{target_lanes}({', '.join(values)})"


def _hub(kind, lanes):
    return HubType(kind[0], int(kind[1:]), lanes)


def _key(type_):
    return f"{type_.kind}{type_.bits}x{type_.lanes}"


def shape_cast_name(source, target) -> str:
    """The name of the helper that reads the bits of a ``source`` value as a ``target`` value."""
    return f"{_key(target)}_from_{_key(source)}"


def _table():
    table = {}
    shapes = [(kind, lanes) for kind in _KINDS for lanes in _LANES]
    for source in shapes:
        for target in shapes:
            size = int(source[0][1:]) * source[1]
            if source == target or size != int(target[0][1:]) * target[1] or size < 16:
                continue
            from_type, to_type = _hub(*source), _hub(*target)
            table[shape_cast_name(from_type, to_type)] = (
                from_type,
                to_type,
                (),
                _expression(*source, *target),
            )
    return table


# Helper name -> the operand's type, the result's type, no other helpers, and the expression.
SHAPE_CASTS = _table()


def keeps_shape_cast(target, source, result) -> bool:
    """Whether the generator of ``target`` writes the bits of a ``source`` value as a ``result`` value itself."""
    if target in _WRITES_EVERY_CAST:
        return True
    narrow = min(source.bits, result.bits)
    same_shape = source.bits == result.bits
    if target in _COPIES_SCALARS and same_shape and source.lanes == 1:
        return True
    if same_shape and narrow == 32:
        return True
    if same_shape and narrow == 16 and source.lanes == 1:
        # :mod:`.half` writes the pair of a half and an integer for the targets that compute halves in 32 bits.
        return target in _WRITES_NARROW_SCALARS or (
            target == "wgsl" and "f" in (source.kind, result.kind)
        )
    if same_shape and narrow == 64:
        return target in _WRITES_WIDE_PAIRS
    if target == "opengl" and narrow == 16 and max(source.bits, result.bits) == 32:
        # The generator keeps every bit of the pair, which ``packHalf2x16`` does not for a NaN.
        half, word = sorted((source, result), key=lambda type_: type_.bits)
        return half.kind == "f" and word.kind in "iu" and word.lanes == 1
    if target == "directx":
        return narrow >= 16 and max(source.lanes, result.lanes) <= 2
    return (
        target in _WRITES_WIDE_PAIRS
        and narrow == 32
        and "f" not in (source.kind, result.kind)
        and max(source.lanes, result.lanes) == 2
    )
