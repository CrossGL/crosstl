"""The precision of GLSL's floating literals.

A GLSL literal without a suffix is a ``float`` (GLSL 4.60 section 4.1.4), so ``double d = 0.1;`` stores the binary32
value nearest 0.1, and ``0.1lf`` is a ``double``. An unsuffixed CrossGL literal is a decimal value that is rounded to the
type its context requires, which reads both as 0.1 in that place. A shader that uses doubles is therefore imported with
``0.1f`` for the first, where rounding to binary32 changes the value, and ``double(0.1)`` for the second.
"""

from __future__ import annotations

import math
import re
import struct

__all__ = ["float_literal", "uses_doubles"]

_DOUBLE = re.compile(
    r"d(?:ouble|vec[234]|mat[234](?:x[234])?)|[\d.][\w.+-]*(?:lf|LF)|\w*Double\w*"
)
_DECIMAL = re.compile(r"(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+")


def uses_doubles(tokens) -> bool:
    """Whether the source of ``tokens`` names a double type, literal or conversion."""
    return any(_DOUBLE.fullmatch(str(token[1])) for token in tokens)


def float_literal(text) -> str:
    """The CrossGL spelling of the unsuffixed literal ``text``, which keeps its binary32 value in a double's place."""
    if not _DECIMAL.fullmatch(text):
        return text
    value = float(text)
    try:
        rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return text
    return text if rounded == value or math.isinf(rounded) else f"{text}f"
