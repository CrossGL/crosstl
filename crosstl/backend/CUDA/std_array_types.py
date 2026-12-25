"""The spelling of ``std::array<T, N>`` in source types."""

from __future__ import annotations

import re

from .function_templates import _split_top_level

_NAMES = ("array", "std::array", "cuda::std::array", "thrust::array")
_WHOLE = re.compile(r"\s*(?:::)?\s*(?P<name>[\w:]+)\s*<(?P<arguments>.*)>\s*", re.S)

__all__ = ["array_parts", "extents_spelling"]


def array_parts(text):
    """The element type and the count of the type ``std::array<T, N>``, or ``None`` for any other type."""
    match = _WHOLE.fullmatch(str(text or ""))
    if match is None or match["name"] not in _NAMES:
        return None
    parts = [part.strip() for part in _split_top_level(match["arguments"])]
    return tuple(parts) if len(parts) == 2 and all(parts) else None


def extents_spelling(text):
    """``text`` with each ``std::array<T, N>`` that is the whole type written ``T[N]``."""
    extents = ""
    parts = array_parts(text)
    while parts is not None:
        text, count = parts
        extents += f"[{count}]"
        parts = array_parts(text)
    return f"{text}{extents}"
