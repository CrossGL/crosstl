"""OpenGL ES extension directives that GLSL ES output enables for the constructs it writes.

GLSL ES reserves ``noperspective`` (ESSL 3.20 section 3.8); GL_NV_shader_noperspective_interpolation, an OpenGL ES
3.0 extension, defines it. The ``gles`` target enables the extension when the program uses the qualifier. WebGL 2
has no such extension, so its output leaves the line out and the version requirements refuse the qualifier.
"""

from __future__ import annotations

import re

__all__ = ["NOPERSPECTIVE_EXTENSION", "require_es_extensions"]

NOPERSPECTIVE_EXTENSION = "GL_NV_shader_noperspective_interpolation"

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_NOPERSPECTIVE_USE = re.compile(r"(?:^|[\s(])noperspective\s+(?=[A-Za-z_])", re.M)
_EXTENSION_DIRECTIVE = re.compile(r"^\s*#\s*extension\s+([A-Za-z_]\w*)", re.M)
_VERSION = re.compile(r"^[ \t]*#version[^\n]*\n", re.M)


def require_es_extensions(code, enabled):
    """``code`` with the extension directives its GLSL ES constructs need, when ``enabled``."""
    if not enabled or not isinstance(code, str):
        return code
    text = _COMMENT.sub(" ", code)
    if not _NOPERSPECTIVE_USE.search(text):
        return code
    if NOPERSPECTIVE_EXTENSION in _EXTENSION_DIRECTIVE.findall(text):
        return code
    line = f"#extension {NOPERSPECTIVE_EXTENSION} : require\n"
    version = _VERSION.search(code)
    if version is None:
        return line + code
    return code[: version.end()] + line + code[version.end() :]
