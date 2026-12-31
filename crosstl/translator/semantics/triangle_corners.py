"""HLSL's reads of the hit triangle's corners as the arrays of the other ray tracing languages.

Shader Model 6.10 returns the corners in a structure: ``TriangleObjectPositions().p0`` in a hit shader, and
``q.CommittedTriangleObjectPositions().p1`` or ``q.CandidateTriangleObjectPositions().p2`` of a ray query. CrossGL has
GLSL's and SPIR-V's arrays for both, ``gl_HitTriangleVertexPositionsEXT[0]`` and ``q.CommittedTriangleVertexPositions()``,
in object space too (SPV_KHR_ray_tracing_position_fetch).

:func:`read_triangle_corners` writes each read of a corner as the element of the array for SPIR-V and Slang, and the hit
shader's for GLSL. GLSL's ray query fills an array in a statement of its own, which no expression replaces, so a query
is refused there. So is a use of the whole structure. For Metal, :mod:`.hlsl_triangle_corners` goes on from the arrays.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import call_name
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["read_triangle_corners"]

_FUNCTION = "TriangleObjectPositions"
_METHOD = re.compile(r"(Candidate|Committed)TriangleObjectPositions")
_ARRAY = "gl_HitTriangleVertexPositionsEXT"
_CORNERS = {"p0": 0, "p1": 1, "p2": 2}
_QUERY_TARGETS = frozenset({"vulkan", "spirv", "slang", "metal"})
_TARGETS = _QUERY_TARGETS | {"opengl", "glsl", "gles", "essl"}


def _corners(node, target, defined):
    """The array that holds the corners the call ``node`` returns, or ``None``."""
    if not isinstance(node, A.FunctionCallNode) or node.arguments:
        return None
    if isinstance(node.function, A.MemberAccessNode):
        method = _METHOD.fullmatch(node.function.member)
        if method is None or target not in _QUERY_TARGETS:
            return None
        name = f"{method.group(1)}TriangleVertexPositions"
        return A.RayQueryOpNode(name, node.function.object_expr, [])
    if call_name(node) == _FUNCTION and not defined:
        return A.IdentifierNode(_ARRAY)
    return None


def read_triangle_corners(program, target) -> None:
    """Rewrite the reads of ``program`` in place for ``target``."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    nodes = list(program.walk())
    defined = any(isinstance(n, A.FunctionNode) and n.name == _FUNCTION for n in nodes)
    for node in nodes:
        for field, key in child_slot_list(node):
            read = get_child(node, field, key)
            if not isinstance(read, A.MemberAccessNode) or read.member not in _CORNERS:
                continue
            corners = _corners(read.object_expr, target, defined)
            if corners is None:
                continue
            corner = A.LiteralNode(_CORNERS[read.member], A.PrimitiveType("int"))
            element = A.ArrayAccessNode(corners, corner)
            element.source_location = read.source_location
            set_child(node, field, key, element)
