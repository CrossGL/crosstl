"""Program identifiers that are keywords of Slang, renamed for Slang output.

A GLSL, HLSL or CrossGL program may name a variable ``new`` or ``defer``, which slangc v2026.20 refuses with "syntax
error". Most of Slang's keywords, such as ``func``, ``property`` or ``extension``, stay usable as names, so
:data:`SLANG_KEYWORDS` lists only those that slangc refuses as a variable, function, member or type.
"""

from __future__ import annotations

from .hlsl_keyword_names import rename_keyword_names

__all__ = ["SLANG_KEYWORDS", "rename_slang_keyword_names"]

SLANG_KEYWORDS = frozenset("""
    This __target_switch class defer enum functype let new no_diff operator spirv_asm struct throw try typealias
    typedef
    """.split())


def rename_slang_keyword_names(ast):
    """``ast``, or a renamed copy when it declares a name that Slang reserves."""
    return rename_keyword_names(ast, SLANG_KEYWORDS)
