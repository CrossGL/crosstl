"""``make_signed`` and ``make_unsigned`` of Metal's type traits library.

``metal::make_signed_t<T>`` and ``typename metal::make_signed<T>::type`` name the signed integer type of ``T``'s size, and
``make_unsigned`` the unsigned one ([meta.trans.sign])::

    template <typename IdxT>
    kernel void columns(constant vec<make_signed_t<IdxT>, 4>& sizes [[buffer(0)]], ...);

``expand_signedness_traits`` writes a reference whose argument is a built-in integer type as the type it names, because the
type decides buffer elements, locals and further template arguments. The traits are not defined for ``bool`` and
floating-point types, and a source may declare such a name itself: both are left as written.
"""

from __future__ import annotations

import re

__all__ = ["expand_signedness_traits"]

_INTEGER_PAIRS = (
    ("char", "uchar"),
    ("short", "ushort"),
    ("int", "uint"),
    ("long", "ulong"),
    ("int8_t", "uint8_t"),
    ("int16_t", "uint16_t"),
    ("int32_t", "uint32_t"),
    ("int64_t", "uint64_t"),
)
_UNSIGNED = {
    name: unsigned for signed, unsigned in _INTEGER_PAIRS for name in (signed, unsigned)
}
_SIGNED = {
    name: signed for signed, unsigned in _INTEGER_PAIRS for name in (signed, unsigned)
}
_RESULTS = {"make_signed": _SIGNED, "make_unsigned": _UNSIGNED}

_REFERENCE_RE = re.compile(
    r"(?<![\w:.])(?:typename\s+)?(?:(?:::\s*)?metal\s*::\s*)?"
    r"(?:(?P<alias>make_signed|make_unsigned)_t\s*<\s*(?P<argument>\w+)\s*>"
    r"|(?P<trait>make_signed|make_unsigned)\s*<\s*(?P<operand>\w+)\s*>\s*::\s*type\b)"
)
_DECLARATION_RE = re.compile(
    r"\b(?:struct|class|union|using)\s+(?P<name>make_(?:un)?signed(?:_t)?)\b"
)


def expand_signedness_traits(text: str, source: str) -> str:
    """``text`` with each reference to a trait of a built-in integer type written as the type it names in ``source``."""

    if "make_signed" not in text and "make_unsigned" not in text:
        return text
    declared = {match.group("name") for match in _DECLARATION_RE.finditer(source)}

    def result(match: re.Match) -> str:
        trait = match.group("alias") or match.group("trait")
        name = f"{trait}_t" if match.group("alias") else trait
        if name in declared:
            return match.group()
        argument = match.group("argument") or match.group("operand")
        if argument not in _RESULTS[trait]:
            return match.group()
        return _RESULTS[trait][argument]

    return _REFERENCE_RE.sub(result, text)
