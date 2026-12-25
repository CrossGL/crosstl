"""OpenGL ES extension directives that GLSL ES output enables for the constructs it writes, and its derivatives.

GLSL ES reserves ``noperspective`` (ESSL 3.20 section 3.8); GL_NV_shader_noperspective_interpolation, an OpenGL ES
3.0 extension, defines it. The ``gles`` target enables the extension when the program uses the qualifier. WebGL 2
has no such extension, so its output leaves the line out and the version requirements refuse the qualifier.

``gl_ClipDistance`` and ``gl_CullDistance`` exist in GLSL ES through GL_EXT_clip_cull_distance alone, which the
``gles`` target enables for a program that uses one. WebGL 2 has an extension of another name that a page must ask
for first (WEBGL_clip_cull_distance), so its output refuses them.

GLSL ES has ``dFdx``, ``dFdy`` and ``fwidth`` without the fine and coarse forms of GLSL 4.50. Which of the two a plain
derivative computes is left to the implementation (GLSL 4.60 section 8.14.1), so GLSL ES output writes both forms as
the plain one, as Metal output does.
"""

from __future__ import annotations

import re

__all__ = [
    "CLIP_CULL_EXTENSION",
    "NOPERSPECTIVE_EXTENSION",
    "es_derivative_name",
    "require_es_extensions",
]

NOPERSPECTIVE_EXTENSION = "GL_NV_shader_noperspective_interpolation"

CLIP_CULL_EXTENSION = "GL_EXT_clip_cull_distance"

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_NOPERSPECTIVE_USE = re.compile(r"(?:^|[\s(])noperspective\s+(?=[A-Za-z_])", re.M)
_CLIP_CULL_USE = re.compile(r"\bgl_(?:Clip|Cull)Distance\b")
_USES = (
    (_NOPERSPECTIVE_USE, NOPERSPECTIVE_EXTENSION),
    (_CLIP_CULL_USE, CLIP_CULL_EXTENSION),
)
_EXTENSION_DIRECTIVE = re.compile(r"^\s*#\s*extension\s+([A-Za-z_]\w*)", re.M)
_VERSION = re.compile(r"^[ \t]*#version[^\n]*\n", re.M)
_DERIVATIVE = re.compile(r"(dFdx|dFdy|fwidth)(?:Fine|Coarse)")


def es_derivative_name(codegen, name):
    """The function that GLSL output calls for the built-in ``name``: a plain derivative in GLSL ES."""
    match = _DERIVATIVE.fullmatch(name) if isinstance(name, str) else None
    if match is None or not codegen.glsl_version_is_es(
        getattr(codegen, "current_glsl_version_line", None)
    ):
        return name
    return match.group(1)


def require_es_extensions(code, enabled):
    """``code`` with the extension directives its GLSL ES constructs need, when ``enabled``."""
    if not enabled or not isinstance(code, str):
        return code
    text = _COMMENT.sub(" ", code)
    declared = _EXTENSION_DIRECTIVE.findall(text)
    lines = "".join(
        f"#extension {extension} : require\n"
        for use, extension in _USES
        if use.search(text) and extension not in declared
    )
    if not lines:
        return code
    version = _VERSION.search(code)
    if version is None:
        return lines + code
    return code[: version.end()] + lines + code[version.end() :]
