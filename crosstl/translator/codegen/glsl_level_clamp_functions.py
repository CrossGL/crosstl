"""The functions of GL_ARB_sparse_texture_clamp for OpenGL drivers that do not have it.

GLSL output limits the level of detail of a sample through that extension's functions, such as ``textureClampARB``.
Mesa's drivers and Apple's do not have the extension, and ``#extension ... : require`` is an error there.
:func:`with_level_clamp_functions` asks for the extension only where it exists, and defines the functions that the
program calls elsewhere:

.. code-block:: glsl

    #ifdef GL_ARB_sparse_texture_clamp
    #extension GL_ARB_sparse_texture_clamp : require
    #else
    vec4 textureClampARB(sampler2D image, vec2 place, float least) {
        ...
    }
    #endif

:mod:`~crosstl.translator.semantics.glsl_es_level_clamps` tells how they work out the level. A level-of-detail bias
that the host sets on the texture or its sampler is part of the level, and OpenGL adds it once more to an explicit
one, so there the limited level lies above the limit by that bias.

A program keeps the plain line if it calls a function that cannot be written: an offset has to be a constant, so it
cannot be a parameter, and only a 2D depth texture can be compared at a given level.
"""

from __future__ import annotations

import re

from ..semantics.glsl_es_level_clamps import level_statements
from .texture_lod_clamp import GLSL_LOD_CLAMP_EXTENSION

__all__ = ["with_level_clamp_functions"]

_LINE = f"#extension {GLSL_LOD_CLAMP_EXTENSION} : require\n"
_CALL = re.compile(r"\b(?:sparseT|t)exture\w*ClampARB\b")
_FUNCTIONS = {
    "textureClamp": "textureClampARB",
    "textureCompareClamp": "textureClampARB",
    "textureGradClamp": "textureGradClampARB",
    "textureCompareGradClamp": "textureGradClampARB",
}
# Sampler type without its prefix -> its shape, the size of a place in it and the coordinates with derivatives.
_SAMPLERS = {
    "sampler1D": ("1D", 1, 1),
    "sampler2D": ("2D", 2, 2),
    "sampler2DArray": ("2DArray", 3, 2),
    "sampler3D": ("3D", 3, 3),
    "samplerCube": ("Cube", 3, 3),
    "sampler2DShadow": ("2D", 3, 2),
}


def _function(operation, sampler, bias):
    """The text of the function of ``operation`` on a ``sampler``, or ``None`` when GLSL has no form for it."""
    name = _FUNCTIONS.get(operation)
    prefix = sampler[0] if sampler[:1] in ("i", "u") else ""
    shape, lanes, varying = _SAMPLERS.get(sampler[len(prefix) :], (None, 0, 0))
    if name is None or shape is None:
        return None
    gradient = name == "textureGradClampARB"
    place = f"vec{lanes}" if lanes > 1 else "float"
    vector = f"vec{varying}" if varying > 1 else "float"
    parameters = [f"{sampler} image", f"{place} place"]
    if gradient:
        parameters += [f"{vector} right", f"{vector} below"]
    parameters.append("float least")
    if bias:
        parameters.append("float bias")
    result = "float" if sampler.endswith("Shadow") else f"{prefix}vec4"
    statements = level_statements(shape, lanes, varying, "image", gradient, bias)
    statements += (
        "if (least <= 0.0 || level - 4.0 >= least) {\n"
        "    return textureGrad(image, place, right, below);\n"
        "}\n"
        "return textureLod(image, place, max(level, least));\n"
    )
    body = re.sub(r"^(?=.)", "    ", _nested(statements), flags=re.M)
    return f"{result} {name}({', '.join(parameters)}) {{\n{body}}}\n"


def _nested(statements):
    """``statements`` with the blocks of the cube map computation indented."""
    lines, depth = [], 0
    for line in statements.splitlines():
        if line.startswith("}"):
            depth -= 1
        lines.append("    " * depth + line if not line.startswith(" ") else line)
        if line.endswith("{"):
            depth += 1
    return "\n".join(lines) + "\n"


def with_level_clamp_functions(code, calls) -> str:
    """``code`` with the functions of its clamped ``calls``: operation, sampler type and whether it has a bias."""
    if _LINE not in code:
        return code
    calls = sorted(calls)
    texts = [_function(*each) for each in calls]
    named = {_FUNCTIONS.get(operation) for operation, _, _ in calls}
    if None in texts or not set(_CALL.findall(code)) <= named:
        return code
    guard = f"#ifdef {GLSL_LOD_CLAMP_EXTENSION}\n{_LINE}#endif\n"
    code = code.replace(_LINE, guard, 1)
    anywhere, fragment = [], []
    for (operation, _, _), text in zip(calls, texts):
        (anywhere if "Grad" in operation else fragment).append(text)
    functions = "".join(dict.fromkeys(anywhere))
    if fragment:
        fragment = "".join(dict.fromkeys(fragment))
        # A file with several stages is compiled once for each, and only one of them has derivatives.
        if "#ifdef GL_FRAGMENT_SHADER\n" in code:
            fragment = f"#ifdef GL_FRAGMENT_SHADER\n{fragment}#endif\n"
        functions += fragment
    index = _after_extensions(code)
    block = f"#ifndef {GLSL_LOD_CLAMP_EXTENSION}\n{functions}#endif\n"
    return code[:index] + block + code[index:]


def _after_extensions(code):
    """The index after the last ``#extension`` line of ``code`` and the conditional blocks around it."""
    last = max(match.end() for match in re.finditer(r"^#extension\b", code, re.M))
    depth = 0
    for line in re.finditer(r"^[^\n]*(?:\n|\Z)", code, re.M):
        directive = re.match(r"#[ \t]*(if|endif)", line.group())
        if directive:
            depth += 1 if directive.group(1) == "if" else -1
        if line.end() > last and depth == 0:
            return line.end()
    return len(code)
