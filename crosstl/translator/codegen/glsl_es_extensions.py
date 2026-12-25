"""OpenGL ES extension directives that GLSL ES output enables for the constructs it writes, and its derivatives.

GLSL ES reserves ``noperspective`` (ESSL 3.20 section 3.8); GL_NV_shader_noperspective_interpolation, an OpenGL ES
3.0 extension, defines it. The ``gles`` and ``webgl`` targets enable the extension when the program uses the qualifier.

``gl_ClipDistance`` and ``gl_CullDistance`` exist in GLSL ES through GL_EXT_clip_cull_distance alone, which the
``gles`` target enables for a program that uses one.

``gl_ViewportIndex``, which a geometry shader writes and a fragment shader reads, is GL_OES_viewport_array's, an
OpenGL ES 3.2 extension; WebGL has no geometry shaders.

``layout(index = 1)`` on a fragment output, the second colour that blending may use, is GL_EXT_blend_func_extended's in
both, which a page asks for as ``WEBGL_blend_func_extended``.

WebGL 2 is GLSL ES 3.00 and has these extensions too, the distances under the name GL_ANGLE_clip_cull_distance. It also
has OpenGL ES 3.0's extensions for what GLSL ES 3.20 made part of the language: the variables of a sample
(GL_OES_sample_variables), and ``sample in`` and ``interpolateAt...`` (GL_OES_shader_multisample_interpolation). All
four are community approved extensions of WebGL. A page asks for them with ``getExtension``, as
``WEBGL_clip_cull_distance``, ``NV_shader_noperspective_interpolation``, ``OES_sample_variables`` and
``OES_shader_multisample_interpolation``, before it compiles the shader.

GLSL ES has ``dFdx``, ``dFdy`` and ``fwidth`` without the fine and coarse forms of GLSL 4.50. Which of the two a plain
derivative computes is left to the implementation (GLSL 4.60 section 8.14.1), so GLSL ES output writes both forms as
the plain one, as Metal output does.
"""

from __future__ import annotations

import re

__all__ = [
    "CLIP_CULL_EXTENSION",
    "NOPERSPECTIVE_EXTENSION",
    "WEBGL_CLIP_CULL_EXTENSION",
    "es_derivative_name",
    "require_es_extensions",
]

NOPERSPECTIVE_EXTENSION = "GL_NV_shader_noperspective_interpolation"

CLIP_CULL_EXTENSION = "GL_EXT_clip_cull_distance"
WEBGL_CLIP_CULL_EXTENSION = "GL_ANGLE_clip_cull_distance"
SAMPLE_VARIABLES_EXTENSION = "GL_OES_sample_variables"
SAMPLE_INTERPOLATION_EXTENSION = "GL_OES_shader_multisample_interpolation"

VIEWPORT_EXTENSION = "GL_OES_viewport_array"

BLEND_EXTENSION = "GL_EXT_blend_func_extended"

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_NOPERSPECTIVE_USE = re.compile(r"(?:^|[\s(])noperspective\s+(?=[A-Za-z_])", re.M)
_CLIP_CULL_USE = re.compile(r"\bgl_(?:Clip|Cull)Distance\b")
_BLEND_INDEX_USE = re.compile(r"\blayout\s*\([^()]*\bindex\s*=")
_USES = (
    (_BLEND_INDEX_USE, BLEND_EXTENSION),
    (_NOPERSPECTIVE_USE, NOPERSPECTIVE_EXTENSION),
    (_CLIP_CULL_USE, CLIP_CULL_EXTENSION),
    (re.compile(r"\bgl_ViewportIndex\b"), VIEWPORT_EXTENSION),
)
_WEBGL_USES = (
    (_BLEND_INDEX_USE, BLEND_EXTENSION),
    (_NOPERSPECTIVE_USE, NOPERSPECTIVE_EXTENSION),
    (_CLIP_CULL_USE, WEBGL_CLIP_CULL_EXTENSION),
    (
        re.compile(
            r"\bgl_(?:SampleID|SamplePosition|SampleMaskIn|SampleMask|NumSamples|MaxSamples)\b"
        ),
        SAMPLE_VARIABLES_EXTENSION,
    ),
    (
        re.compile(
            r"\binterpolateAt(?:Centroid|Sample|Offset)\s*\(|(?:^|[\s(])sample\s+(?:in|out)\b",
            re.M,
        ),
        SAMPLE_INTERPOLATION_EXTENSION,
    ),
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


def require_es_extensions(code, enabled, webgl=False):
    """``code`` with the extension directives its GLSL ES constructs need, when ``enabled`` or for ``webgl``."""
    uses = _WEBGL_USES if webgl else _USES if enabled else ()
    if not uses or not isinstance(code, str):
        return code
    text = _COMMENT.sub(" ", code)
    declared = _EXTENSION_DIRECTIVE.findall(text)
    lines = "".join(
        f"#extension {extension} : require\n"
        for use, extension in uses
        if use.search(text) and extension not in declared
    )
    if not lines:
        return code
    version = _VERSION.search(code)
    if version is None:
        return lines + code
    return code[: version.end()] + lines + code[version.end() :]
