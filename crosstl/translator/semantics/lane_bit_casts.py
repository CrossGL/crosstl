"""Bit casts between vectors of other lane widths, written as CrossGL helper functions.

``as_type<uchar4>(word)`` in Metal keeps the bits of a value and reads them as another type of the same size: four bytes
from one word, two halves from a float, a 64-bit integer from two words. The generators write such a cast where their
language has one, which most have between types of as many lanes only, and refused the others.
:func:`lower_lane_bit_casts` turns those into a call of a helper that takes the value apart with conversions and shifts:

.. code-block:: c

    u8vec4 cgl_rule_bits_u8vec4_of_uint(uint cgl_v) {
        return u8vec4(uint8_t(cgl_v & 255u), uint8_t((cgl_v >> 8u) & 255u), ...);
    }

The first lane is the least significant part, as in MSL section 2.21, on every little-endian GPU. A half value is read
and written one lane at a time through ``as_type<ushort>`` and ``as_type<half>``, or through ``packHalf2x16`` for a
target without them. A cast of a value to its own type is a conversion, which keeps it. A cast of an operand of an
unknown type is left to the generator, and so is one between types of different sizes.
"""

from __future__ import annotations

import functools
import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .bit_reinterpretations import PREFIX, _spelling
from .helpers import HELPER_MARK, _parse
from .hub_types import HubType, call_name, iter_functions, type_from_name
from .rewrite import call, clone
from .scoped_walk import ScopedWalker

__all__ = ["BitCastSizeError", "helper_source", "lower_lane_bit_casts"]

_MARK = "lane_bit_casts"
_CAST = re.compile(r"(?:as_type|bitcast)<(.+)>")
# HLSL's casts, which name the type of a lane.
_LANE_TYPES = {"asfloat16": ("f", 16), "asuint16": ("u", 16), "asint16": ("i", 16)}
_METAL_LANES = {"asfloat16": "half", "asuint16": "ushort", "asint16": "short"}


class BitCastSizeError(TranslationDiagnostic):
    """A bit cast between types of different sizes, which no language has."""

    def __init__(self, target, given, result):
        sizes = [
            f"{_spelling_of(value)} ({value.bits * value.lanes} bits)"
            for value in (given, result)
        ]
        self.missing_capabilities = ("translation.bit-cast-size",)
        super().__init__(
            f"{target} cannot bitcast {sizes[0]} to {sizes[1]}; total bit widths must match",
            target=target,
            code=f"{CODE_PREFIX}bit-cast-size",
        )


def _is_half(value):
    return value.kind == "f" and value.bits == 16


def _directx(given, result):
    narrow, size = min(given.bits, result.bits), given.bits * given.lanes
    if given.bits == result.bits:
        return narrow < 64 or given.lanes == 1
    return (narrow, size) in ((16, 32), (32, 64))


def _opengl(given, result):
    narrow, size = min(given.bits, result.bits), given.bits * given.lanes
    floats = {value.bits for value in (given, result) if value.kind == "f"}
    if given.bits == result.bits:
        return given.lanes == 1 or 16 not in floats
    if narrow == 16:
        return size == 32 and floats == {16}
    return narrow == 32 and size == 64 and not floats


def _vulkan(given, result):
    if given.bits == result.bits and given.lanes == 1:
        return not (_is_half(given) and result.kind == "i")
    return min(given.bits, result.bits) == 32 or given.bits == result.bits == 64


def _wgsl(given, result):
    if given.lanes == 1 and given.bits == result.bits == 16:
        return "f" in (given.kind, result.kind) and result.kind != "i"
    return given.bits == result.bits == 32


def _slang(given, result):
    if given.bits == result.bits and given.lanes == 1:
        return True
    return result.bits >= 32 or (_is_half(result) and result.lanes != 3)


def _cuda(given, result):
    return given.lanes == result.lanes == 1 or given.bits == result.bits == 32


def _words_only(given, result):
    return given.bits == result.bits == 32


# Target -> whether its generator writes a cast from one type to another itself. Metal writes all.
_WRITTEN = {
    "directx": _directx,
    "opengl": _opengl,
    "vulkan": _vulkan,
    "wgsl": _wgsl,
    "slang": _slang,
    "rust": _words_only,
    "cuda": _cuda,
    "hip": _cuda,
    "mojo": _words_only,
}
# The targets whose generators do not compare the sizes themselves, SPIR-V's only for narrow types.
_UNCHECKED_SIZES = frozenset({"mojo", "slang", "vulkan", "wgsl"})
# The targets whose output declares 8- and 16-bit integers as such.
_NARROW_INTEGERS = frozenset({"cuda", "hip", "slang"})
# The targets that have the bits of a half value only as half a word.
_PACKING = frozenset({"cuda", "hip", "mojo", "rust"})
_ALIASES = {
    "hlsl": "directx",
    "dx11": "directx",
    "dx12": "directx",
    "d3d11": "directx",
    "d3d12": "directx",
    "glsl": "opengl",
    "webgl": "opengl",
    "gles": "opengl",
    "essl": "opengl",
    "spirv": "vulkan",
}


def _words(given, packing):
    """The bits of ``v`` as unsigned integers of 32 bits, the last with zeros above a smaller size."""
    lanes = (
        [f"v.{lane}" for lane in "xyzw"[: given.lanes]] if given.lanes > 1 else ["v"]
    )
    if given.bits == 64:
        if given.kind == "f":
            return [
                f"unpackDouble2x32({lane}).{half}" for lane in lanes for half in "xy"
            ]
        return [
            word
            for lane in lanes
            for word in (
                f"uint({lane} & 4294967295{'ul' if given.kind == 'u' else 'l'})",
                f"uint(uint64_t({lane}) >> 32u)",
            )
        ]
    if given.bits == 32:
        convert = "asuint" if given.kind == "f" else "uint"
        return [lane if given.kind == "u" else f"{convert}({lane})" for lane in lanes]
    if _is_half(given) and packing:
        lanes = [f"float({lane})" for lane in lanes] + ["0.0"] * (given.lanes % 2)
        pairs = zip(lanes[::2], lanes[1::2])
        return [f"packHalf2x16(vec2({low}, {high}))" for low, high in pairs]
    if _is_half(given):
        lanes = [f"as_type<ushort>({lane})" for lane in lanes]
    mask = f"{(1 << given.bits) - 1}u"
    parts = [f"(uint({lane}) & {mask})" for lane in lanes]
    count = 32 // given.bits
    return [
        " | ".join(
            f"({part} << {given.bits * place}u)" if place else part
            for place, part in enumerate(parts[start : start + count])
        )
        for start in range(0, len(parts), count)
    ]


def _lanes(result, words, packing):
    """The lanes of ``result`` from the 32-bit ``words``."""
    if result.bits == 64:
        pairs = zip(words[::2], words[1::2])
        if result.kind == "f":
            return [f"packDouble2x32(uvec2({low}, {high}))" for low, high in pairs]
        lanes = [f"(uint64_t({high}) << 32u) | uint64_t({low})" for low, high in pairs]
        return lanes if result.kind == "u" else [f"int64_t({lane})" for lane in lanes]
    if result.bits == 32:
        if result.kind == "u":
            return words
        return [
            f"{'asfloat' if result.kind == 'f' else 'int'}({word})" for word in words
        ]
    count, lanes = 32 // result.bits, []
    for lane in range(result.lanes):
        word, place = words[lane // count], result.bits * (lane % count)
        if result.kind == "i":
            shifted = f"int(({word}) << {32 - result.bits - place}u)"
            lanes.append(f"int{result.bits}_t({shifted} >> {32 - result.bits})")
            continue
        if packing and result.kind == "f":
            half = "y" if place else "x"
            lanes.append(f"float16_t(unpackHalf2x16({word}).{half})")
            continue
        value = f"(({word}) >> {place}u) & {(1 << result.bits) - 1}u"
        value = f"uint{result.bits}_t({value})"
        lanes.append(f"as_type<half>({value})" if result.kind == "f" else value)
    return lanes


@functools.lru_cache(maxsize=None)
def helper_source(given, result, packing=False) -> str:
    """The CrossGL helper that reads the bits of a ``given`` value as a ``result``."""
    words, lines = _words(given, packing), []
    if len(words) < given.lanes or given.bits != 32:
        # Each word is used for several lanes.
        lines = [f"uint w{place} = {word};" for place, word in enumerate(words)]
        words = [f"w{place}" for place in range(len(words))]
    value = ", ".join(_lanes(result, words, packing))
    spelled = _spelling_of(result)
    value = value if result.lanes == 1 else f"{spelled}({value})"
    text = f"{spelled} {_name(given, result)}({_spelling_of(given)} v) {{ {' '.join(lines)} return {value}; }}"
    # A reserved name hides no resource of the program.
    return re.sub(r"\b(v|w\d)\b", r"cgl_\1", text)


def _spelling_of(value):
    if value.kind == "f" and value.bits == 32:
        return "float" if value.lanes == 1 else f"vec{value.lanes}"
    return _spelling(value)


def _name(given, result):
    return f"{PREFIX}{_spelling_of(result)}_of_{_spelling_of(given)}"


@functools.lru_cache(maxsize=None)
def _definition(given, result, packing):
    text = helper_source(given, result, packing)
    (function,) = _parse("shader __cgl_rule_helpers {\n" + text + "\n}\n")
    return function


def lower_lane_bit_casts(program, target) -> int:
    """Rewrite the bit casts that ``target`` does not write itself; returns how many there were."""
    target = str(target or "").lower()
    if target in _ALIASES:
        target = _ALIASES[target]
    written = _WRITTEN.get(target)
    if written is None and target != "metal" or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Casts(program, target, written)
    walker.run_program()
    defined = {function.name for function in iter_functions(program)}
    added = []
    for given, result in walker.needed:
        if _name(given, result) not in defined:
            function = clone(_definition(given, result, target in _PACKING))
            function.annotations[HELPER_MARK] = _MARK
            added.append(function)
    program.functions[0:0] = added
    return walker.rewritten


class _Casts(ScopedWalker):
    def __init__(self, program, target, written):
        super().__init__(program)
        self.target = target
        self.written = written
        self.needed: dict = {}  # The pairs of types, in the order of their first use.
        self.rewritten = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or len(node.arguments or []) != 1:
            return
        name = call_name(node)
        cast = _CAST.fullmatch(name)
        if cast is None and name not in _LANE_TYPES:
            return
        given = self.scope.infer(node.arguments[0])
        if given is None or given.kind == "b":
            return
        if cast is not None:
            result = type_from_name(cast[1])
        else:
            result = HubType(*_LANE_TYPES[name], given.lanes)
        if result is None or result.kind == "b":
            return
        if result.bits * result.lanes != given.bits * given.lanes:
            narrow = min(result.bits, given.bits) < 32
            if self.target in _UNCHECKED_SIZES and (narrow or self.target != "vulkan"):
                raise BitCastSizeError(self.target, given, result)
            return
        # An enclosing cast reads the type of this one.
        node.annotations["cgl_rule_type"] = result
        if self.target == "metal":
            if name in _LANE_TYPES:
                node.function = node.name = A.IdentifierNode(
                    f"as_type<{_METAL_LANES[name]}{result.lanes if result.lanes > 1 else ''}>"
                )
            return
        if name in _LANE_TYPES and self.target == "slang":
            return  # Slang has the same functions.
        converts = given == result or (
            given.bits == result.bits and "f" not in (given.kind, result.kind)
        )
        # The other generators cast the 32 bits that hold a narrow integer, where its sign is another one.
        narrow = given.bits < 32 and (
            given == result or converts and self.target not in _NARROW_INTEGERS
        )
        if not narrow and (
            self.written(given, result) or given == result and given.bits == 32
        ):
            return
        self.rewritten += 1
        unsigned = HubType("u", result.bits, result.lanes)
        if converts:
            # A conversion between the signed and the unsigned integers of one width keeps the bits.
            name = _spelling_of(result)
        elif result.kind == "i" and result.lanes == 1 and self.written(given, unsigned):
            # The target writes the cast to an unsigned integer, whose conversion keeps the bits.
            node.arguments[0] = call(
                f"as_type<{_spelling_of(unsigned)}>", node.arguments
            )
            name = _spelling_of(result)
        else:
            self.needed[given, result] = True
            name = _name(given, result)
        node.function = node.name = A.IdentifierNode(name)
