"""HLSL semantics for CrossGL's conservative depth layouts.

CrossGL spells GLSL's conservative depth layout (GL_ARB_conservative_depth, GLSL 4.20 section 4.4.2.3) as an
attribute next to the fragment depth output: ``out float gl_FragDepth @depth_greater;`` at stage level, or
``float depth @gl_FragDepth @depth_greater;`` in an output structure. HLSL states the same promise with the depth
semantic itself (Shader Model 5, "Conservative Depth Output"):

- ``depth_greater`` is ``SV_DepthGreaterEqual`` and ``depth_less`` is ``SV_DepthLessEqual``; DXC lowers them to
  the ``DepthGreater`` and ``DepthLess`` execution modes in SPIR-V;
- ``depth_any`` makes no promise and ``depth_unchanged`` promises the depth the rasterizer computed, which HLSL has
  no semantic for; both are ``SV_Depth``, which writes the same value without the promise.

A depth layout on anything other than the fragment depth output has no HLSL meaning and is refused.
"""

from __future__ import annotations

import re

from ..refusals import DirectXRefusal

__all__ = ["hlsl_conservative_depth_semantic", "interpolate_conservative_position"]

_DEPTH_SEMANTICS = {
    "depth_any": "SV_Depth",
    "depth_unchanged": "SV_Depth",
    "depth_greater": "SV_DepthGreaterEqual",
    "depth_less": "SV_DepthLessEqual",
}
_DEPTH_NAMES = {"gl_fragdepth", "sv_depth"}
_CONSERVATIVE = re.compile(r":\s*SV_Depth(?:GreaterEqual|LessEqual)\b", re.IGNORECASE)
_POSITION = re.compile(
    r"(?P<before>^[ \t]*|[(,][ \t]*)(?P<declared>float4 \w+\s*:\s*SV_Position\b)",
    re.IGNORECASE | re.MULTILINE,
)


def interpolate_conservative_position(code):
    """``code`` with the interpolation that a conservative depth output asks of the position a shader reads.

    The validator of DXIL takes ``SV_Position`` beside such an output only as ``linear_noperspective_centroid`` or
    ``linear_noperspective_sample``.
    """
    if not isinstance(code, str) or not _CONSERVATIVE.search(code):
        return code
    return _POSITION.sub(r"\g<before>noperspective centroid \g<declared>", code)


def _attribute_name(attribute):
    return str(getattr(attribute, "name", "") or "")


def hlsl_conservative_depth_semantic(node):
    """The HLSL depth semantic ``node``'s depth layout attribute names, or ``None`` when it carries none."""
    attributes = list(getattr(node, "attributes", None) or [])
    layouts = [
        _attribute_name(attribute).lower()
        for attribute in attributes
        if _attribute_name(attribute).lower() in _DEPTH_SEMANTICS
    ]
    if not layouts:
        return None
    name = str(getattr(node, "name", "") or "")
    if len(set(layouts)) > 1:
        raise DirectXRefusal(
            f"DirectX cannot give '{name}' the conservative depth layouts "
            f"{', '.join(sorted(set(layouts)))} at once: HLSL's depth semantic states one"
        )
    semantic = str(getattr(node, "semantic", "") or "")
    named = {name.lower(), semantic.lower()} | {
        _attribute_name(attribute).lower() for attribute in attributes
    }
    if not named & _DEPTH_NAMES:
        raise DirectXRefusal(
            f"DirectX cannot apply the conservative depth layout '{layouts[0]}' to '{name}': "
            "HLSL states it only through the fragment depth output's semantic"
        )
    return _DEPTH_SEMANTICS[layouts[0]]
