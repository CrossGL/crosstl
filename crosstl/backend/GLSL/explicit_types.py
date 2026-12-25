"""The 32- and 64-bit type names of GL_EXT_shader_explicit_arithmetic_types.

The extension names every arithmetic type with its width. ``uint32_t`` and ``u32vec2`` are other names of ``uint`` and
``uvec2`` ("The following are exactly equivalent"), and so are those of ``int``, ``float`` and ``double``. The lexer reads
them as the core names, so that no later step has to know them. A shader that enables neither this extension nor
GL_NV_gpu_shader5 may use the names for its own variables, and those stay.
"""

import re

__all__ = ["explicit_type_names"]

_DIRECTIVE = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+(\w+)[ \t]*:[ \t]*(require|enable|warn)\b",
    re.MULTILINE,
)
_EXTENSION = "GL_EXT_shader_explicit_arithmetic_types"
_ALL = "GL_NV_gpu_shader5"


def _names():
    names = {
        "int32_t": "int",
        "uint32_t": "uint",
        "float32_t": "float",
        "float64_t": "double",
    }
    for lanes in "234":
        names[f"i32vec{lanes}"] = f"ivec{lanes}"
        names[f"u32vec{lanes}"] = f"uvec{lanes}"
        names[f"f32vec{lanes}"] = f"vec{lanes}"
        names[f"f64vec{lanes}"] = f"dvec{lanes}"
        names[f"f32mat{lanes}"] = f"mat{lanes}"
        names[f"f64mat{lanes}"] = f"dmat{lanes}"
        for rows in "234":
            names[f"f32mat{lanes}x{rows}"] = f"mat{lanes}x{rows}"
            names[f"f64mat{lanes}x{rows}"] = f"dmat{lanes}x{rows}"
    return names


_NAMES = _names()


def explicit_type_names(code):
    """The type names that ``code`` enables, each with its core name."""
    enabled = any(
        name.startswith(_EXTENSION) or name == _ALL
        for name, _behavior in _DIRECTIVE.findall(code)
    )
    return _NAMES if enabled else {}
