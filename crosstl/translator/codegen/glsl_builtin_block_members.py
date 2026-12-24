"""GLSL ES redeclarations of the built-in ``gl_PerVertex`` block that the program does not need.

A SPIR-V module from glslang declares every ``gl_PerVertex`` member (``gl_Position``, ``gl_PointSize``,
``gl_ClipDistance`` and ``gl_CullDistance``) whatever the shader writes, and its import redeclares the block with
all of them. In GLSL ES that redeclaration costs more than it expresses: GLSL ES 3.00 and 3.10 have no
``gl_PerVertex`` block in the vertex shader at all, and the two distances exist only through
GL_EXT_clip_cull_distance. GLSL ES 3.20 declares the block implicitly in every stage that has one (section 7.1), and
a separable program may use that intrinsic definition instead of a redeclaration (OpenGL ES 3.2 section 7.4.1). So a
GLSL ES program drops a redeclaration when every member it names is one the implicit block declares with the same
type (``gl_Position`` and ``gl_PointSize``) and no member carries a qualifier that only the redeclaration states. An
``invariant`` output member is the one exception: it becomes ``invariant gl_Position;``, which every GLSL ES version
accepts for a built-in output (GLSL ES 3.00 section 4.6.1). A redeclaration whose program names ``gl_ClipDistance``
or ``gl_CullDistance`` stays, so the extension and refusal checks still see it.

Desktop GLSL keeps every redeclaration as it is: each stage is translated on its own, and stages linked into one
program must redeclare the block the same way (GLSL 4.60 section 7.1), which a per-stage selection of members would
break; separable programs of GLSL 4.10 to 4.40 also need the redeclaration.
"""

from __future__ import annotations

import re

__all__ = ["omit_implicit_es_builtin_blocks"]

_BLOCK = re.compile(
    r"^[ \t]*(?P<qualifiers>(?:[a-z]+\s+)*)(?:in|out)\s+gl_PerVertex\s*\{"
    r"(?P<body>[^{}]*)\}(?P<tail>[^;{}\n]*);[ \t]*\n?",
    re.M,
)
_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_NAME = re.compile(r"\bgl_[A-Za-z_]\w*\b")
_PRECISION = r"(?:(?:highp|mediump|lowp)\s+)?"
# The members of the implicit block, declared with their own type and no other qualifier.
_IMPLICIT_MEMBERS = {
    "gl_Position": re.compile(
        rf"^(?P<invariant>invariant\s+)?{_PRECISION}vec4\s+gl_Position$"
    ),
    "gl_PointSize": re.compile(
        rf"^(?P<invariant>invariant\s+)?{_PRECISION}float\s+gl_PointSize$"
    ),
}
_OUTPUT = re.compile(r"^\s*out\s+gl_PerVertex\b")
_INVARIANT_REDECLARATION = re.compile(r"^[ \t]*invariant\s+(gl_\w+)\s*;", re.M)
_MEMBER_NAME = re.compile(r"\b(gl_[A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$")


def _named_builtins(code, blocks):
    """The ``gl_`` names the program text uses outside its ``gl_PerVertex`` block declarations."""
    pieces = []
    start = 0
    for block in blocks:
        pieces.append(code[start : block.start()])
        start = block.end()
    pieces.append(code[start:])
    return set(_NAME.findall(_COMMENTS.sub(" ", "".join(pieces))))


def _implicit_block(block, used, invariant_names):
    """The declarations that replace ``block`` when the implicit ``gl_PerVertex`` covers it, or ``None``.

    The implicit block covers ``block`` when it declares every member the program names with the same type. The
    replacement is empty, or redeclares the ``invariant`` members of an output block on their own.
    """
    if block.group("qualifiers").strip():
        return None
    output = _OUTPUT.match(block.group(0)) is not None
    invariant = []
    for statement in _COMMENTS.sub(" ", block.group("body")).split(";"):
        declaration = " ".join(statement.split())
        if not declaration:
            continue
        match = _MEMBER_NAME.search(declaration)
        if match is None:
            return None
        name = match.group(1)
        if name not in used:
            continue
        pattern = _IMPLICIT_MEMBERS.get(name)
        member = None if pattern is None else pattern.match(declaration)
        if member is None:
            return None
        if member.group("invariant"):
            if not output:
                return None
            if name not in invariant_names:
                invariant.append(f"invariant {name};\n")
    return "".join(invariant)


def omit_implicit_es_builtin_blocks(code):
    """GLSL ES ``code`` without the ``gl_PerVertex`` redeclarations the implicit block already covers."""
    if not isinstance(code, str) or "gl_PerVertex" not in code:
        return code
    blocks = list(_BLOCK.finditer(code))
    if not blocks:
        return code
    used = _named_builtins(code, blocks)
    # Built-in outputs the program already redeclares invariant on their own.
    invariant_names = set(_INVARIANT_REDECLARATION.findall(code))
    rendered = []
    start = 0
    for block in blocks:
        rendered.append(code[start : block.start()])
        start = block.end()
        replacement = _implicit_block(block, used, invariant_names)
        rendered.append(block.group(0) if replacement is None else replacement)
    rendered.append(code[start:])
    return "".join(rendered)
