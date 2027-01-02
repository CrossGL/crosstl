"""Recognize a GLSL program that uses resources under Vulkan rules only."""

from __future__ import annotations

import re

__all__ = ["vulkan_only_extension"]

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_VULKAN_ONLY = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+"
    r"GL_EXT_(?:ray_query|ray_tracing|mesh_shader|buffer_reference2?)"
    r"[ \t]*:[ \t]*(?:require|enable)\b",
    re.MULTILINE,
)


def vulkan_only_extension(code: str) -> re.Match[str] | None:
    """Find the first Vulkan-only extension, retaining its position for inserting directives."""
    if "GL_EXT_" not in code:
        return None
    if "/*" in code:
        # A block comment can contain an entire directive or stand in for whitespace in one.
        code = _COMMENT.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), code)
    return _VULKAN_ONLY.search(code)
