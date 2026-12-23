"""The offset argument of HLSL's ``EvaluateAttributeSnapped``.

GLSL's ``interpolateAtOffset(interpolant, offset)`` (GLSL 4.60, 8.13.2), SPIR-V's ``InterpolateAtOffset`` and
CrossGL's ``interpolate_at_offset`` take a ``vec2`` offset in pixels from the pixel center. HLSL's
``EvaluateAttributeSnapped(attribute, int2 offset)`` takes the offset as 4-bit signed fixed point in sixteenths of a
pixel, ``-8`` to ``7`` on each axis (``-0.5`` to ``0.4375`` pixels). HLSL output used to pass the ``float2`` offset
as it stood, which DXC converted to ``int2`` by truncation: an offset of ``0.25`` pixels became ``0``, the center.

A floating-point offset is now scaled to sixteenths, snapped down to the grid and clamped to the 4-bit range. GLSL
leaves the range and granularity of offsets to the implementation (at least 4 bits of subpixel precision, and a
range from at most ``-0.5`` to at least ``0.5`` minus that precision), so a 4-bit grid on ``[-0.5, 0.4375]`` is
one a conforming implementation may use, and an offset on that grid is exact. An integer offset (HLSL's own, which
the HLSL importer carries through as it is) is already in sixteenths and is passed unchanged.
"""

from __future__ import annotations

__all__ = ["SNAPPED_OFFSET_FUNCTIONS", "hlsl_snapped_offset"]

# The CrossGL spellings of an offset interpolation, which lower to EvaluateAttributeSnapped.
SNAPPED_OFFSET_FUNCTIONS = frozenset({"interpolateAtOffset", "interpolate_at_offset"})

_INTEGER_PREFIXES = (
    "int",
    "uint",
    "ivec",
    "uvec",
    "i16vec",
    "u16vec",
    "short",
    "ushort",
)


def _is_integer_offset(type_name):
    name = str(type_name or "").strip().lower()
    return name.startswith(_INTEGER_PREFIXES)


def hlsl_snapped_offset(codegen, argument):
    """The ``int2`` HLSL expression of the offset ``argument`` of an offset interpolation."""
    rendered = codegen.generate_expression(argument)
    if _is_integer_offset(codegen.expression_result_type(argument)):
        return rendered
    return f"int2(clamp(floor(({rendered}) * 16.0), -8.0, 7.0))"
