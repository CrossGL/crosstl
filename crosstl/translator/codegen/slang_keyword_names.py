"""Program identifiers that Slang reads as keywords or as its own types, renamed for Slang output.

A Metal or GLSL program may name a variable ``vector``, ``defer`` or ``typealias``. slangc parses some of these as the
start of a statement or an expression, and a variable ``vector`` hides the type of ``vector<uint8_t, 4>``. Each such
name gets underscores behind it. The names are those that slangc 2026.20 rejected as a variable, a parameter, a
function, a structure, a member or a constant of an otherwise valid program.
"""

from __future__ import annotations

from .hlsl_keyword_names import rename_keyword_names

__all__ = ["SLANG_KEYWORDS", "rename_slang_keyword_names"]

SLANG_KEYWORDS = frozenset("""
    defer functype no_diff spirv_asm typealias vector
    """.split())


def rename_slang_keyword_names(ast):
    """``ast``, or a renamed copy when it declares a name that Slang reserves."""
    return rename_keyword_names(ast, SLANG_KEYWORDS)
