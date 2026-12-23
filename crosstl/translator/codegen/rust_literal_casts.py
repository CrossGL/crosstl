"""Negative integer literals cast with ``as`` in the Rust output.

Rust infers the type of an unsuffixed integer literal from a cast it is the operand of, so ``(-3) as u32`` makes
``-3`` a ``u32`` literal, which cannot be negated (E0600), while CrossGL's ``uint(-3)`` converts the ``int`` -3. The
generator writes a negated literal as ``(-3)``; :func:`type_negative_literal_casts` gives every such operand of a
cast the ``i32`` suffix of CrossGL's ``int`` literal, so the cast converts an ``i32`` as CrossGL does (two's
complement for an unsigned target, sign extension for a wider one). String literals are left as they are.
"""

from __future__ import annotations

import re

__all__ = ["type_negative_literal_casts"]

_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
# ``(-3) as T`` and ``(-0x3)as T``: a parenthesised negated literal without a suffix, not a call's argument list.
_NEGATIVE_CAST_OPERAND = re.compile(
    r"(?<![\w)\].!])\(\s*-\s*(\d+|0[xX][0-9a-fA-F]+)\s*\)(\s*as\b)"
)


def _type_segment(segment: str) -> str:
    return _NEGATIVE_CAST_OPERAND.sub(r"(-\1i32)\2", segment)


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
