"""Fragment shader interlock critical sections in HLSL output.

GL_ARB_fragment_shader_interlock, and SPV_EXT_fragment_shader_interlock that CrossTL imports as the same two calls,
order the accesses between ``beginInvocationInterlockARB()`` and ``endInvocationInterlockARB()`` of the fragments that
cover one pixel. HLSL has no critical section. A rasterizer-ordered view (``RasterizerOrderedByteAddressBuffer``,
``RasterizerOrderedTexture2D``, ...) orders the accesses that overlapping pixel shader invocations make to it in
primitive order (Direct3D 11.3 and Shader Model 5.1 rasterizer ordered views), the ``*_ordered`` modes' ordering; the
``*_unordered`` and per-sample modes need less, so they keep every result the source can produce.

HLSL output lowers a section as Metal output does (:mod:`.metal_fragment_interlock`): every resource the section
reaches is marked ``@rasterizer_ordered``, which the generator writes as that resource's rasterizer-ordered view, and
the two calls are removed. Interlock calls that another stage's entry reaches have no HLSL lowering, so the program
is then left as it is and the generator refuses the calls instead of dropping them.
"""

from __future__ import annotations

from .metal_fragment_interlock import (
    BEGIN_INTERLOCK,
    END_INTERLOCK,
    _functions_by_name,
    _reached_names,
    lower_metal_fragment_interlocks,
)
from .stage_utils import function_stage_name, normalize_stage_name

__all__ = ["lower_hlsl_fragment_interlocks"]

_INTERLOCK_FUNCTIONS = frozenset({BEGIN_INTERLOCK, END_INTERLOCK})


def _other_stage_entries(ast):
    """The entry functions of every stage but the fragment stage."""
    entries = [
        function
        for function in getattr(ast, "functions", []) or []
        if function_stage_name(function) not in (None, "fragment")
    ]
    for stage_type, stage in (getattr(ast, "stages", {}) or {}).items():
        entry = getattr(stage, "entry_point", None)
        if entry is not None and normalize_stage_name(stage_type) != "fragment":
            entries.append(entry)
    return entries


def _other_stage_calls_interlock(ast):
    roots = [
        entry.body
        for entry in _other_stage_entries(ast)
        if getattr(entry, "body", None) is not None
    ]
    if not roots:
        return False
    return bool(_reached_names(roots, _functions_by_name(ast)) & _INTERLOCK_FUNCTIONS)


def lower_hlsl_fragment_interlocks(ast):
    """Return ``ast`` with each fragment interlock section written as rasterizer-ordered resources.

    Returns ``ast`` itself when no fragment stage calls the interlock functions, or when another stage calls them;
    the input AST is not modified.
    """
    if not hasattr(ast, "walk") or _other_stage_calls_interlock(ast):
        return ast
    return lower_metal_fragment_interlocks(ast)
