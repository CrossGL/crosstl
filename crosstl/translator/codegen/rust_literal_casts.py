"""Negative integer literals cast with ``as`` in the Rust output.

Rust infers the type of an unsuffixed integer literal from a cast it is the operand of, so ``(-3) as u32`` makes
``-3`` a ``u32`` literal, which cannot be negated (E0600), while CrossGL's ``uint(-3)`` converts the ``int`` -3. The
generator writes a negated literal as ``(-3)``; :func:`type_negative_literal_casts` gives every such operand of a
cast the ``i32`` suffix of CrossGL's ``int`` literal, so the cast converts an ``i32`` as CrossGL does (two's
complement for an unsigned target, sign extension for a wider one). ``(70000 as i16)`` gets the suffix too, since
rustc rejects a literal that its type does not hold. String literals are left as they are.
"""

from __future__ import annotations

import re

__all__ = ["type_negative_literal_casts"]

_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
# ``(-3) as T`` and ``(-0x3)as T``: a parenthesised negated literal without a suffix, not a call's argument list.
_NEGATIVE_CAST_OPERAND = re.compile(
    r"(?<![\w)\].!])\(\s*-\s*(\d+|0[xX][0-9a-fA-F]+)\s*\)(\s*as\b)"
)
# ``(70000 as i16)``: an unsuffixed literal that may not fit the narrow type it is cast to.
_NARROW_CAST = re.compile(r"\((\d{3,10})( as ([iu])(8|16)\))")


def _narrow_cast(match) -> str:
    literal, rest, sign, bits = match.groups()
    fits = int(literal) < 2 ** (int(bits) - (sign == "i"))
    return match.group(0) if fits else f"({literal}i32{rest}"


def _type_segment(segment: str) -> str:
    segment = _NEGATIVE_CAST_OPERAND.sub(r"(-\1i32)\2", segment)
    return _NARROW_CAST.sub(_narrow_cast, segment)


def type_negative_literal_casts(code: str) -> str:
    """``code`` with every negated unsuffixed integer literal that is cast with ``as`` typed ``i32``."""
    pieces = []
    position = 0
    for string in _STRING.finditer(code):
        pieces.append(_type_segment(code[position : string.start()]))
        pieces.append(string.group(0))
        position = string.end()
    pieces.append(_type_segment(code[position:]))
    return "".join(pieces)
