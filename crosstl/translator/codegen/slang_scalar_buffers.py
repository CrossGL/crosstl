"""Structured buffers whose elements Slang must place by its scalar layout.

slangc lays out the elements of a ``StructuredBuffer`` by the target's own rules: C layout for HLSL, but std430 for
SPIR-V and GLSL, unless a command-line option asks for another one. A ``RWStructuredBuffer<float3>`` then has a
16-byte stride there, while the HLSL buffer it came from holds a value every 12 bytes. Slang's second type argument
fixes the rules in the source: ``RWStructuredBuffer<float3, ScalarDataLayout>`` aligns every vector to its scalar for
every target, which is the layout of an HLSL structured buffer.

:mod:`..semantics.structured_layouts` marks the buffers that need it with ``@ scalar_buffer_elements``. Only the
declaration spells the argument; the accesses are the same.
"""

from __future__ import annotations

import re

__all__ = ["is_scalar_buffer", "slang_scalar_buffer_type"]

_STRUCTURED_BUFFER = re.compile(
    r"(?P<type>\w*StructuredBuffer\s*<.*[^\s])\s*>(?P<arrays>(?:\s*\[[^\[\]]*\])*)"
)


def is_scalar_buffer(node):
    """Whether ``node`` declares a structured buffer marked for the scalar layout."""
    return any(
        str(getattr(attribute, "name", "")) == "scalar_buffer_elements"
        for attribute in getattr(node, "attributes", None) or []
    )


def slang_scalar_buffer_type(mapped_type, node):
    """``mapped_type`` with ``ScalarDataLayout`` when ``node`` is a structured buffer marked for it."""
    if not isinstance(mapped_type, str) or not is_scalar_buffer(node):
        return mapped_type
    match = _STRUCTURED_BUFFER.fullmatch(mapped_type.strip())
    if match is None:
        return mapped_type
    return f"{match.group('type')}, ScalarDataLayout>{match.group('arrays')}"
