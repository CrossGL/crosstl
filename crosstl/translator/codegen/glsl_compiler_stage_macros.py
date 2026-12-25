"""Stage guards that glslang's own macros open.

A GLSL program with several stages keeps each one behind a macro (``#ifdef GL_FRAGMENT_SHADER``), which the host
defines when it compiles a stage. glslang, and so glslc, defines a macro for the stage it compiles, under other names
than these guards for three stages. It refuses a ``#define`` of a name that starts with ``GL_``, so the guards of those
stages name both macros.
"""

import re

__all__ = ["COMPILER_STAGE_MACROS", "open_guards_to_compiler_macros"]

# The macro of a guard -> the macro that glslang defines for the same stage.
COMPILER_STAGE_MACROS = {
    "GL_TESS_CONTROL_SHADER": "GL_TESSELLATION_CONTROL_SHADER",
    "GL_TESS_EVALUATION_SHADER": "GL_TESSELLATION_EVALUATION_SHADER",
    "GL_RAYGEN_SHADER_EXT": "GL_RAY_GENERATION_SHADER_EXT",
}
_NAMES = "|".join(COMPILER_STAGE_MACROS)
_SINGLE_GUARD = re.compile(rf"^#ifdef ({_NAMES})$", re.MULTILINE)
_SHARED_GUARD = re.compile(r"^#if defined\(GL_.*$", re.MULTILINE)
_TEST = re.compile(rf"defined\(({_NAMES})\)")


def _both(match):
    macro = match[1]
    return f"defined({macro}) || defined({COMPILER_STAGE_MACROS[macro]})"


def open_guards_to_compiler_macros(code):
    """``code`` whose stage guards also open for the macros that glslang defines."""
    code = _SHARED_GUARD.sub(lambda line: _TEST.sub(_both, line[0]), code)
    return _SINGLE_GUARD.sub(lambda guard: f"#if {_both(guard)}", code)
