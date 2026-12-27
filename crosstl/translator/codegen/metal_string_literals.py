"""Pointers to the characters of string literals in Metal output.

A string literal is an array of ``const constant char`` in MSL, and C++ converts none to a pointer to ``char`` that is
not ``const``: Apple's compiler finds no matching function for ``report("shader.metal")`` with
``void report(constant char* file)``. CrossGL's ``constant int8*`` does not repeat that its pointee is read only, so a
program with a string literal spells every such pointer ``constant const char*``, to which each other one converts.
"""

from __future__ import annotations

import re

__all__ = ["read_only_character_pointers"]

_TOKENS = re.compile(
    r"//[^\n]*|/\*.*?\*/|^[ \t]*#[^\n]*|'(?:\\.|[^'\\\n])*'"
    r"|(?P<string>\"(?:\\.|[^\"\\\n])*\")"
    r"|(?P<pointer>(?<!const )\bconstant\s+char(?=\s*\*))",
    re.DOTALL | re.MULTILINE,
)


def read_only_character_pointers(code: str) -> str:
    """``code`` with ``constant const char*`` for each ``constant char*``, if it has a string literal."""
    if '"' not in code or "constant char" not in code:
        return code
    if not any(match.group("string") for match in _TOKENS.finditer(code)):
        return code
    return _TOKENS.sub(
        lambda match: "constant const char" if match.group("pointer") else match[0],
        code,
    )
