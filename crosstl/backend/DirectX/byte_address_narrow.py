"""16-bit values in an HLSL byte-address buffer, moved with accesses of the 32-bit words that hold them.

``Load<uint16_t>(a)`` and ``Store<float16_t4>(a, v)`` (HLSL 2018, Shader Model 6.2) take an address that is a multiple
of the size of the widest component, so two bytes for these types. CrossGL's byte-address accesses move words of four
bytes at multiples of four. A load therefore reads each word that holds a component and takes the half it needs. A store
writes a word at once when it gives both halves. For a single half it clears those bits with ``atomicAnd`` and sets them
with ``atomicOr``, so another invocation can write the neighbouring half at the same time and padding keeps its bytes.

Where a component of four or eight bytes stands beside them, every word starts at a known offset. Otherwise the value
may start in the middle of a word, and the function that moves it decides which of the two layouts applies. A single
component needs no such decision: its address gives the word and the number of bits to shift.
"""

from __future__ import annotations

import re

__all__ = [
    "is_narrow_family",
    "narrow_shape",
    "single_move",
    "word_loads",
    "word_stores",
]

# The CrossGL conversion of a component to and from the 16 bits that are stored.
_FROM_BITS = {"float16_t": "asfloat16({})", "int16_t": "asint16({})", "uint16_t": "{}"}
_TO_BITS = {"float16_t": "asuint16({})", "int16_t": "asuint16({})", "uint16_t": "{}"}
_VECTOR = re.compile(r"(float16_t|u?int16_t)([1-4])?")
_TEMPLATE_VECTOR = re.compile(r"vector\s*<\s*(float16_t|u?int16_t)\s*,\s*([1-4])\s*>")
# The bits of a word that a store of its low or its high half keeps.
_KEPT_BITS = ("4294901760u", "65535u")


def narrow_shape(raw_type):
    """``(component type, lanes)`` of a 16-bit scalar or vector HLSL type, or ``None``."""
    text = str(raw_type or "").strip()
    match = _VECTOR.fullmatch(text) or _TEMPLATE_VECTOR.fullmatch(text)
    return None if match is None else (match.group(1), int(match.group(2) or 1))


def is_narrow_family(family):
    return family in _FROM_BITS


def _words(leaves):
    """The 16-bit leaves of each word: ``{word: {half: (path, component type)}}`` with the word's byte offset."""
    words = {}
    for path, (family, _lanes), offset in leaves:
        words.setdefault(offset // 4 * 4, {})[offset % 4 // 2] = (path, family)
    return words


def _address(base, offset):
    return f"{base} + {offset}u" if offset else base


def word_loads(buffer, base, leaves):
    """Statements that assign each 16-bit leaf from the word that holds it."""
    lines = []
    for offset, halves in _words(leaves).items():
        read = f"buffer_load({buffer}, {_address(base, offset)})"
        if len(halves) == 2:
            lines.append(f"uint word{offset} = {read};")
            read = f"word{offset}"
        for half, (path, family) in halves.items():
            bits = f"uint16({read} >> 16u)" if half else f"uint16({read})"
            lines.append(f"{path} = {_FROM_BITS[family].format(bits)};")
    return lines


def word_stores(buffer, base, leaves):
    """Statements that store the 16-bit leaves; bytes of a word that belong to no leaf stay as they are."""
    lines = []
    for offset, halves in _words(leaves).items():
        address = _address(base, offset)
        bits = {
            half: f"uint({_TO_BITS[family].format(path)})"
            for half, (path, family) in halves.items()
        }
        if 1 in bits:
            bits[1] = f"({bits[1]} << 16u)"
        if len(bits) == 2:
            lines.append(f"buffer_store({buffer}, {address}, {bits[0]} | {bits[1]});")
            continue
        ((half, value),) = bits.items()
        lines.append(f"atomicAnd({buffer}, {address}, {_KEPT_BITS[half]});")
        lines.append(f"atomicOr({buffer}, {address}, {value});")
    return lines


def single_move(kind, buffer, path, family):
    """Statements that load or store one component at an ``address`` that is a multiple of two."""
    word, shift = "address & 4294967292u", "uint shift = (address & 2u) * 8u;"
    if kind == "load":
        bits = f"uint16(buffer_load({buffer}, {word}) >> shift)"
        return [shift, f"{path} = {_FROM_BITS[family].format(bits)};"]
    value = f"uint({_TO_BITS[family].format(path)})"
    return [
        shift,
        f"atomicAnd({buffer}, {word}, ~(65535u << shift));",
        f"atomicOr({buffer}, {word}, {value} << shift);",
    ]
