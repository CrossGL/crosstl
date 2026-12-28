"""One spelling per built-in type, to compare template arguments by the types they name.

``vec<float, 2>`` and ``float2`` name one type, and so do ``uint32_t``, ``unsigned int`` and ``uint`` (MSL 2.1, 2.2), so
``Atomic<vec<float, 2>>`` selects ``template <> struct Atomic<float2>`` ([temp.expl.spec]). ``canonical_builtin_type``
returns the short spelling, ``float2`` and ``uint``.
"""

from __future__ import annotations

import re

__all__ = [
    "BUILTIN_SCALAR_SPELLINGS",
    "canonical_builtin_type",
    "canonical_vector_types",
    "one_word_integer_types",
]

BUILTIN_SCALAR_SPELLINGS = {
    "int8_t": "char",
    "uint8_t": "uchar",
    "int16_t": "short",
    "uint16_t": "ushort",
    "int32_t": "int",
    "uint32_t": "uint",
    "int64_t": "long",
    "uint64_t": "ulong",
    "size_t": "ulong",
    "unsigned": "uint",
    "unsigned int": "uint",
    "signed": "int",
    "signed int": "int",
    "unsigned char": "uchar",
    "signed char": "char",
    "unsigned short": "ushort",
    "unsigned long": "ulong",
}
_VECTOR_ELEMENTS = frozenset(
    {
        *BUILTIN_SCALAR_SPELLINGS.values(),
        "bool",
        "half",
        "float",
        "bfloat",
    }
)
_VECTOR_RE = re.compile(
    r"(?<![\w:])(?:(?:::)?metal::)?vec\s*<\s*(?P<element>\w+(?: \w+)?)\s*,\s*(?P<width>[234])\s*>"
)


_SIGN_RE = re.compile(r"\b(?:un)?signed(?: (?:char|short|int|long))?\b")


def one_word_integer_types(text: str) -> str:
    """``text`` with ``unsigned``, ``unsigned int`` and the like written ``uint``: other type names are one word."""

    if "signed" not in text:
        return text
    return _SIGN_RE.sub(
        lambda match: (
            BUILTIN_SCALAR_SPELLINGS[match.group()]
            if match.group() in BUILTIN_SCALAR_SPELLINGS
            # `signed short` is `short`.
            else match.group().partition(" ")[2]
        ),
        text,
    )


def _short_scalar(name: str) -> str:
    return BUILTIN_SCALAR_SPELLINGS[name] if name in BUILTIN_SCALAR_SPELLINGS else name


def canonical_vector_types(text: str) -> str:
    """``text`` with built-in vector types spelled the short way, ``float2`` for ``vec<float, 2>``."""

    def vector(match: re.Match) -> str:
        element = _short_scalar(match.group("element"))
        if element not in _VECTOR_ELEMENTS:
            return match.group()
        return f"{element}{match.group('width')}"

    return _VECTOR_RE.sub(vector, text)


def canonical_builtin_type(text: str) -> str:
    """``text`` with built-in vector types, and ``text`` itself when it is a built-in scalar, spelled the short way."""
    return _short_scalar(canonical_vector_types(text))
