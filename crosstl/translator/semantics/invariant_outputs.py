"""Invariant stage outputs in HLSL and Slang.

GLSL's ``invariant gl_Position``, WGSL's ``@invariant`` and Metal's ``[[invariant]]`` promise that two shaders which
compute an output with the same expressions give it the same value. A depth pass and a colour pass need that for their
positions, or triangles flicker. HLSL and Slang have no such word. Their ``precise`` keeps the compiler from
rearranging the arithmetic that leads to a value, in the functions that compute it as well, which is what makes the
two shaders agree.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.interface_qualifiers import has_invariant_attribute

__all__ = ["compute_invariant_outputs_precisely"]

_TARGETS = {"directx", "slang"}


def _declarations(program):
    """The nodes that can declare a stage output: members, stage variables, and entry points with their parameters."""
    for structure in getattr(program, "structs", None) or []:
        yield from getattr(structure, "members", None) or []
    yield from getattr(program, "global_variables", None) or []
    for stage in (getattr(program, "stages", None) or {}).values():
        yield from getattr(stage, "local_variables", None) or []
        for structure in getattr(stage, "local_structs", None) or []:
            yield from getattr(structure, "members", None) or []
        entry = getattr(stage, "entry_point", None)
        if entry is not None:
            yield entry
            yield from getattr(entry, "parameters", None) or []


def compute_invariant_outputs_precisely(program, target) -> None:
    """Declare the invariant outputs of ``program`` ``precise`` for HLSL and Slang."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    for node in _declarations(program):
        if has_invariant_attribute(node) and not any(
            str(getattr(attribute, "name", "")).lower() == "precise"
            for attribute in node.attributes
        ):
            node.attributes = [*node.attributes, A.AttributeNode("precise", [])]
