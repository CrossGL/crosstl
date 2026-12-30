"""Fragment shading-rate flag constants as values.

GL_EXT_fragment_shading_rate declares four ``const int`` flags that a fragment shader tests ``gl_ShadingRateEXT``
against: ``gl_ShadingRateFlag2VerticalPixelsEXT`` (1), ``gl_ShadingRateFlag4VerticalPixelsEXT`` (2),
``gl_ShadingRateFlag2HorizontalPixelsEXT`` (4) and ``gl_ShadingRateFlag4HorizontalPixelsEXT`` (8). Only GLSL declares
them, and the generators of the other targets printed the names verbatim. SPIR-V's ``FragmentShadingRate`` flags
(``Vertical2Pixels`` = 1 ... ``Horizontal4Pixels`` = 8) and HLSL's ``SV_ShadingRate`` encoding (``D3D12_SHADING_RATE``,
``log2(width) << 2 | log2(height)``) give the same bits the same meaning, so :func:`lower_shading_rate_flags`
replaces each flag with its value for every target but GLSL.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slots, get_child, set_child
from .stage_varyings import int_literal

__all__ = ["SHADING_RATE_FLAGS", "lower_shading_rate_flags"]

_GLSL_TARGETS = frozenset({"opengl", "glsl"})
SHADING_RATE_FLAGS = {
    "gl_ShadingRateFlag2VerticalPixelsEXT": 1,
    "gl_ShadingRateFlag4VerticalPixelsEXT": 2,
    "gl_ShadingRateFlag2HorizontalPixelsEXT": 4,
    "gl_ShadingRateFlag4HorizontalPixelsEXT": 8,
}


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values() if isinstance(stages, dict) else stages)


def _shadowed(program):
    """Names the program declares itself, which keep their meaning."""
    names = {v.name for v in getattr(program, "global_variables", None) or []}
    names |= {c.name for c in getattr(program, "constants", None) or []}
    for stage in _stages(program):
        names |= {v.name for v in getattr(stage, "local_variables", None) or []}
    return names


def _replace(node, replacements):
    count = 0
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.IdentifierNode) and child.name in replacements:
            set_child(node, field, key, int_literal(replacements[child.name]))
            count += 1
        elif isinstance(child, A.ASTNode):
            count += _replace(child, replacements)
    return count


def lower_shading_rate_flags(program, target) -> int:
    """Replace the GLSL shading-rate flag constants ``program`` reads with their values; returns how many."""
    if str(target or "").lower() in _GLSL_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    flags = {
        name: value
        for name, value in SHADING_RATE_FLAGS.items()
        if name not in _shadowed(program)
    }
    return _replace(program, flags) if flags else 0
