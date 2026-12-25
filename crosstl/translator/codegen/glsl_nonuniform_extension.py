"""``nonuniformEXT`` in GLSL output that both Vulkan and OpenGL compile.

GL_EXT_nonuniform_qualifier is an extension of Vulkan GLSL (it needs GL_KHR_vulkan_glsl), and no OpenGL or OpenGL ES
driver has it: ``#extension GL_EXT_nonuniform_qualifier : require`` is a compile error there. glslang accepts the line
under OpenGL rules too, so only a driver shows it. :func:`guard_nonuniform_extension` keeps the extension for Vulkan
and lets the qualifier mean its operand elsewhere:

.. code-block:: glsl

    #ifdef VULKAN
    #extension GL_EXT_nonuniform_qualifier : require
    #else
    #define nonuniformEXT(index) (index)
    #endif

A program that uses an extension which itself exists in Vulkan alone keeps the plain line, and no code for OpenGL.
"""

from __future__ import annotations

import re

from ..semantics.opengl_nonuniform_elements import ARRAY_LENGTH, NATIVE_INDEX

__all__ = ["guard_nonuniform_extension", "write_nonuniform_branches"]

_LINE = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+GL_EXT_nonuniform_qualifier[ \t]*:[ \t]*(?:require|enable|warn)\b[^\n]*\n",
    re.M,
)
_CONDITIONAL = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|endif)\b", re.M)
_VULKAN_ONLY = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+GL_EXT_(?:ray_query|ray_tracing|mesh_shader|buffer_reference2?)[ \t]*:"
    r"[ \t]*(?:require|enable)\b",
    re.M,
)
_USE = re.compile(r"\bnonuniformEXT\s*\(")


_BRANCHES = re.compile(
    rf"^(?P<indent>[ \t]+)if [^\n]*\b{NATIVE_INDEX}\b[^\n]*\{{\n(?P<vulkan>.*?)^(?P=indent)\}}\n"
    # Up to the end of the block around them.
    r"(?P<opengl>.*?)(?=^(?!(?P=indent))[ \t]*\})",
    re.M | re.S,
)


def write_nonuniform_branches(code: str) -> str:
    """Write the two branches of the blocks of :mod:`~crosstl.translator.semantics.opengl_nonuniform_elements`."""

    if NATIVE_INDEX not in code:
        return code
    vulkan_only = _VULKAN_ONLY.search(code)

    def branches(match):
        if vulkan_only:
            return match["vulkan"]
        loop = match["opengl"]
        if array := re.search(r"(\w+)\[candidate\]", loop):
            loop = loop.replace(ARRAY_LENGTH, f"{array.group(1)}.length()")
        return f"#ifdef VULKAN\n{match['vulkan']}#else\n{loop}#endif\n"

    return _BRANCHES.sub(branches, code)


def _is_conditional(code, index):
    depth = 0
    for match in _CONDITIONAL.finditer(code, 0, index):
        depth += -1 if match.group(1) == "endif" else 1
    return depth > 0


def guard_nonuniform_extension(code: str) -> str:
    match = _LINE.search(code)
    if match is None or _VULKAN_ONLY.search(code):
        return code
    if _is_conditional(code, match.start()):
        # A runtime array of the Vulkan branch asked for it; the index of the OpenGL branch may be qualified as well.
        if not _USE.search(code):
            return code
        guard = "#ifndef VULKAN\n#define nonuniformEXT(index) (index)\n#endif\n"
        end = code.index("#endif\n", match.end()) + len("#endif\n")
        return code[:end] + guard + code[end:]
    other = "#else\n#define nonuniformEXT(index) (index)\n" if _USE.search(code) else ""
    guarded = f"#ifdef VULKAN\n{match.group(0).strip()}\n{other}#endif\n"
    return code[: match.start()] + guarded + code[match.end() :]
