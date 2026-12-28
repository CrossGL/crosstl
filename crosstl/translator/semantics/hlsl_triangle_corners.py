"""The hit triangle's corners in HLSL, which Shader Model 6.10 returns as the members of a structure.

GLSL, SPIR-V and Slang have an array of the three corners, in object space (SPV_KHR_ray_tracing_position_fetch)::

    vec3 a = gl_HitTriangleVertexPositionsEXT[0];
    rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, corners);

:func:`write_hlsl_triangle_corners` writes each element as the member that holds it (HLSL proposal 0041)::

    float3 a = TriangleObjectPositions().p0;
    corners[0] = q.CommittedTriangleObjectPositions().p0;    // and [1], [2]

An element whose index the shader computes chooses between the three members. :mod:`.triangle_corners` does the
opposite for HLSL sources.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .stage_varyings import literal_int, replace_statement

__all__ = ["write_hlsl_triangle_corners"]

_ARRAY = "gl_HitTriangleVertexPositionsEXT"
_QUERIES = {
    "CandidateTriangleVertexPositions": "CandidateTriangleObjectPositions",
    "CommittedTriangleVertexPositions": "CommittedTriangleObjectPositions",
}
_MEMBERS = ("p0", "p1", "p2")


def write_hlsl_triangle_corners(program, target) -> None:
    """Rewrite the reads of the corner arrays in ``program`` in place."""
    if target != "directx" or not isinstance(program, A.ShaderNode):
        return
    for block in [node for node in program.walk() if isinstance(node, A.BlockNode)]:
        for statement in list(block.statements):
            filled = _filled_array(statement)
            if filled is not None:
                replace_statement(block, statement, filled)
    for node in list(program.walk()):
        for field, key in child_slot_list(node):
            read = get_child(node, field, key)
            if isinstance(read, A.ArrayAccessNode) and _is_corners(read.array_expr):
                corner = _corner(read.array_expr, read.index_expr)
                if corner is not None:
                    corner.source_location = read.source_location
                    set_child(node, field, key, corner)


def _query(node):
    """``(the ray query, HLSL's method)`` of a call that reads the corners a query found, or ``None``."""
    if isinstance(node, A.RayQueryOpNode):
        query, method = node.query_expr, node.operation
    elif isinstance(node, A.FunctionCallNode) and isinstance(
        node.function, A.MemberAccessNode
    ):
        query, method = node.function.object_expr, node.function.member
    else:
        return None
    return (query, _QUERIES[method]) if method in _QUERIES else None


def _is_corners(node):
    if isinstance(node, A.IdentifierNode):
        return node.name == _ARRAY
    return _query(node) is not None and not node.arguments


def _member(corners, name):
    if isinstance(corners, A.IdentifierNode):
        function = A.IdentifierNode("TriangleObjectPositions")
    else:
        query, method = _query(corners)
        function = A.MemberAccessNode(clone(query), method)
    return A.MemberAccessNode(A.FunctionCallNode(function, []), name)


def _corner(corners, index):
    """The corner ``index`` of the array ``corners``, or ``None`` for an index that changes something."""
    number = literal_int(index)
    if number is not None:
        return _member(corners, _MEMBERS[number]) if 0 <= number < 3 else None
    if not is_pure(index):
        return None
    chosen = _member(corners, _MEMBERS[2])
    for number in (1, 0):
        literal = A.LiteralNode(number, A.PrimitiveType("int"))
        is_chosen = A.BinaryOpNode(clone(index), "==", literal)
        chosen = A.TernaryOpNode(is_chosen, _member(corners, _MEMBERS[number]), chosen)
    return chosen


def _filled_array(statement):
    """The statements that fill an array with the three corners as ``statement`` does, or ``None``."""
    if isinstance(statement, A.VariableNode):
        if not _is_corners(statement.initial_value):
            return None
        corners, place = statement.initial_value, A.IdentifierNode(statement.name)
        statement.initial_value = None
        kept = [statement]
    else:
        node = getattr(statement, "expression", None)
        kept = []
        if isinstance(node, A.AssignmentNode) and _is_corners(node.value):
            corners, place = node.value, node.target
        elif _query(node) is not None and len(node.arguments) == 1:
            corners, place = node, node.arguments[0]
        else:
            return None
        if not is_pure(place):
            return None
    for number, name in enumerate(_MEMBERS):
        literal = A.LiteralNode(number, A.PrimitiveType("int"))
        element = A.ArrayAccessNode(clone(place), literal)
        store = A.AssignmentNode(element, _member(corners, name))
        kept.append(A.ExpressionStatementNode(store))
    return kept
