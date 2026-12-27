"""``(T*)p`` and ``reinterpret_cast<T*>(p)`` in CUDA and HIP source.

CrossGL spells a cast to a pointer as C does, ``(T*)p``. The importers used to write the conversion call ``ptr<T>(p)``,
which names no function, so every target refused the program or copied the call into its output. A cast to ``T&`` is
``*(T*)&object``.
"""

from __future__ import annotations

import re

__all__ = ["crossgl_cast", "referenced_type"]

_POINTER = re.compile(r"ptr<\s*(?!void\b|ptr<|auto\b)(.+?)\s*>\Z", re.S)


def crossgl_cast(target_type: str, expression: str) -> str:
    """``expression`` converted to the CrossGL type ``target_type``."""
    pointer = _POINTER.match(target_type)
    if pointer is None:
        return f"{target_type}({expression})"
    if not re.fullmatch(r"\w+", expression) and not _parenthesized(expression):
        expression = f"({expression})"
    return f"(({pointer.group(1)}*){expression})"


def referenced_type(target_type: str) -> str | None:
    """``T`` of a cast to ``T&``, which names the object it is given as a ``T`` ([expr.reinterpret.cast])."""
    text = target_type.strip()
    return text[:-1].strip() if text.endswith("&") and text[-2:] != "&&" else None


def _parenthesized(text: str) -> bool:
    if not text.startswith("("):
        return False
    depth = 0
    for index, character in enumerate(text):
        depth += (character == "(") - (character == ")")
        if depth == 0:
            return index == len(text) - 1
    return False
