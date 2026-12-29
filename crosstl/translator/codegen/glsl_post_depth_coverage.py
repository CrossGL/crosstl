"""``layout(post_depth_coverage) in;`` and its extension in GLSL output.

GL_ARB_post_depth_coverage defines the layout for GLSL and GL_EXT_post_depth_coverage for GLSL ES; the second does not
imply early tests, so the layout for them stands beside it (:mod:`..semantics.post_depth_coverage`).
"""

from __future__ import annotations

import re

from .stage_utils import requests_post_depth_coverage

__all__ = ["post_depth_coverage_layout", "require_post_depth_coverage_extension"]

_EXTENSIONS = ("GL_ARB_post_depth_coverage", "GL_EXT_post_depth_coverage")
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_LAYOUT_USE = re.compile(r"\blayout\s*\([^()]*\bpost_depth_coverage\b")
_DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*extension[ \t]+(\w+)", re.M)
_VERSION = re.compile(r"^[ \t]*#[ \t]*version\b[^\n]*\n", re.M)


def post_depth_coverage_layout(stage_layout_qualifiers):
    """The layout line of a fragment stage with these layouts, or nothing."""
    if requests_post_depth_coverage(stage_layout_qualifiers):
        return "layout(post_depth_coverage) in;\n"
    return ""


def require_post_depth_coverage_extension(code, is_es):
    """``code`` with the directive of the layout's extension where it uses the layout without one."""
    if not isinstance(code, str) or "post_depth_coverage" not in code:
        return code
    text = _COMMENT.sub(" ", code)
    if not _LAYOUT_USE.search(text):
        return code
    if set(_EXTENSIONS) & set(_DIRECTIVE.findall(text)):
        return code
    line = f"#extension {_EXTENSIONS[bool(is_es)]} : require\n"
    version = _VERSION.search(code)
    start = version.end() if version else 0
    return code[:start] + line + code[start:]
