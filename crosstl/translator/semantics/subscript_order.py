"""The order in which the source language evaluates the subscripts of a place such as ``grid[i][i++]``.

C++17, GLSL, Slang and WGSL evaluate them from the first to the last. DXC evaluates the index of an array before the
array itself, so ``grid[i][i++]`` reads the row that ``i`` names after the step. It evaluates a vector, a matrix and a
buffer before their index, ``positions[i][i++]`` of an array of vectors reads the element that ``i`` names before it.

The readers of HLSL and Slang write ``m[row][column]`` as ``m[column][row]``, the subscripts of a CrossGL matrix, while
both languages evaluate the row first.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import element_type_node

__all__ = ["evaluated_subscripts"]


def evaluated_subscripts(place, order, node_type):
    """The nodes that index something in ``place``, in the order in which the source language evaluates them.

    ``order`` is the :class:`.assignment_order.AssignmentOrder` of the source and ``node_type`` returns the type of an
    expression.
    """
    if isinstance(place, A.MemberAccessNode):
        return evaluated_subscripts(place.object_expr, order, node_type)
    if isinstance(place, A.SwizzleNode):
        return evaluated_subscripts(place.vector_expr, order, node_type)
    if not isinstance(place, A.ArrayAccessNode):
        return []
    indexed = place.array_expr
    if order.last_subscript_first and isinstance(node_type(indexed), A.ArrayType):
        return [place, *evaluated_subscripts(indexed, order, node_type)]
    if order.rows_first and _is_column(indexed, node_type):
        matrix = evaluated_subscripts(indexed.array_expr, order, node_type)
        return [*matrix, place, indexed]
    return [*evaluated_subscripts(indexed, order, node_type), place]


def _is_column(expression, node_type):
    """Whether ``expression`` is a column of a matrix."""
    if not isinstance(expression, A.ArrayAccessNode):
        return False
    declared = node_type(expression.array_expr)
    return declared is not None and element_type_node(declared) is None
