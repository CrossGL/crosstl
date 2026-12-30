"""The hit triangle's corners in HLSL and Metal, which have no array of them.

GLSL, SPIR-V and Slang have an array of the three corners, in object space (SPV_KHR_ray_tracing_position_fetch)::

    vec3 a = gl_HitTriangleVertexPositionsEXT[0];
    rayQueryGetIntersectionTriangleVertexPositionsEXT(q, true, corners);

:func:`write_hlsl_triangle_corners` writes each element as the member that holds it (HLSL proposal 0041)::

    float3 a = TriangleObjectPositions().p0;
    corners[0] = q.CommittedTriangleObjectPositions().p0;    // and [1], [2]

An element whose index the shader computes chooses between the three members. :mod:`.triangle_corners` does the
opposite for HLSL sources.

Metal reports a pointer to the primitive data that the host stores with each triangle, so the corners are read from
there (:mod:`..codegen.metal_ray_pipeline` tells what the host stores). :func:`write_metal_triangle_corners` leaves only
elements: ``vec3(gl_HitTriangleVertexPositionsEXT[i])`` in a hit shader, whose array the generator replaces, and
``q.CommittedTriangleVertexPosition(i)`` for a ray query.

Any other use of the array, such as an argument, reads a local copy of the three corners.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .stage_varyings import literal_int, replace_statement

__all__ = ["write_hlsl_triangle_corners", "write_metal_triangle_corners"]

_ARRAY = "gl_HitTriangleVertexPositionsEXT"
_QUERIES = {
    "CandidateTriangleVertexPositions": "CandidateTriangleObjectPositions",
    "CommittedTriangleVertexPositions": "CommittedTriangleObjectPositions",
}
_MEMBERS = ("p0", "p1", "p2")
_COPY = "crossgl_triangle_corners"


def write_hlsl_triangle_corners(program, target) -> None:
    """Rewrite the reads of the corner arrays in ``program`` in place for HLSL."""
    if target == "directx" and isinstance(program, A.ShaderNode):
        _write_corners(program, _hlsl_corner)


def write_metal_triangle_corners(program, target) -> None:
    """Rewrite the reads of the corner arrays in ``program`` in place for Metal."""
    if target == "metal" and isinstance(program, A.ShaderNode):
        _write_corners(program, _metal_corner)


def _write_corners(program, corner_of):
    """Replace each read of a corner with ``corner_of(array, index)``, where that is not ``None``."""
    for function in iter_functions(program):
        _copy_whole_array(function)
    for block in [node for node in program.walk() if isinstance(node, A.BlockNode)]:
        for statement in list(block.statements):
            filled = _filled_array(statement, corner_of)
            if filled is not None:
                replace_statement(block, statement, filled)
    for node in list(program.walk()):
        for field, key in child_slot_list(node):
            read = get_child(node, field, key)
            if isinstance(read, A.ArrayAccessNode) and _is_corners(read.array_expr):
                corner = corner_of(read.array_expr, read.index_expr)
                if corner is not None:
                    corner.source_location = read.source_location
                    set_child(node, field, key, corner)


def _copy_whole_array(function):
    """Let ``function`` read a local copy of the hit triangle's corners where it uses the array as a value."""
    body = getattr(function, "body", None)
    if not isinstance(body, A.BlockNode):
        return
    whole = []
    for node in body.walk():
        if isinstance(node, (A.VariableNode, A.AssignmentNode)):
            continue
        for field, key in child_slot_list(node):
            read = get_child(node, field, key)
            if isinstance(read, A.IdentifierNode) and read.name == _ARRAY:
                if not (isinstance(node, A.ArrayAccessNode) and field == "array_expr"):
                    whole.append((node, field, key))
    if not whole:
        return
    used = {getattr(node, "name", None) for node in function.walk()}
    name = _COPY
    while name in used:
        name += "_"
    for node, field, key in whole:
        set_child(node, field, key, A.IdentifierNode(name))
    vec3 = A.VectorType(A.PrimitiveType("float"), 3)
    three = A.LiteralNode(3, A.PrimitiveType("int"))
    copy = A.VariableNode(name, A.ArrayType(vec3, three), A.IdentifierNode(_ARRAY))
    body.statements.insert(0, copy)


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


def _metal_corner(corners, index):
    """The corner ``index`` of the array ``corners`` in a hit shader or of a ray query, as Metal output reads it."""
    if isinstance(corners, A.IdentifierNode):
        element = A.ArrayAccessNode(A.IdentifierNode(_ARRAY), index)
        return A.FunctionCallNode(A.IdentifierNode("vec3"), [element])
    query, _method = _query(corners)
    method = (
        corners.operation
        if isinstance(corners, A.RayQueryOpNode)
        else corners.function.member
    )
    return A.RayQueryOpNode(method[:-1], clone(query), [index])


def _hlsl_corner(corners, index):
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


def _filled_array(statement, corner_of):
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
    for number in range(len(_MEMBERS)):
        literal = A.LiteralNode(number, A.PrimitiveType("int"))
        element = A.ArrayAccessNode(clone(place), literal)
        store = A.AssignmentNode(element, corner_of(corners, clone(literal)))
        kept.append(A.ExpressionStatementNode(store))
    return kept
