"""Whether a program moves a pointer through an array that is a member of a local structure.

.. code-block:: c

    struct Queue { float items[4]; } queue;
    for (float* p = queue.items; p != queue.items + 4; ++p) sum += *p;

HLSL and SPIR-V output keep a pointer into a local array as an index beside the array's name. A member has no name of
its own, and the generators compared, subtracted or moved such a pointer as if the index were its address, which gave
wrong values. :mod:`.memory_pointers` follows a pointer to any place, so :func:`moves_through_members` finds these
programs for it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    function_body_nodes,
    program_function_nodes,
)
from .hub_types import iter_structs
from .pointer_places import is_pointer_type

__all__ = ["moves_through_members"]

_STEPS = frozenset({"++", "--"})
_POINTER_OPERATORS = frozenset({"+", "-", "==", "!=", "<", "<=", ">", ">="})


def _array_members(program):
    return {
        member.name
        for struct in iter_structs(program)
        for member in getattr(struct, "members", None) or []
        if isinstance(getattr(member, "member_type", None), A.ArrayType)
        and member.member_type.size is not None
    }


def moves_through_members(program) -> bool:
    """Whether a function of ``program`` steps, adds to or compares a pointer into an array member of a local."""
    members = _array_members(program)
    if not members:
        return False
    return any(
        _moves(list(function_body_nodes(function)), members)
        for function in program_function_nodes(program)
        if getattr(function, "body", None) is not None
    )


def _moves(nodes, members):
    variables = [node for node in nodes if isinstance(node, A.VariableNode)]
    pointers = {node.name for node in variables if is_pointer_type(node.var_type)}
    if not pointers:
        return False
    objects = {node.name for node in variables} - pointers

    def is_member_array(node):
        if not isinstance(node, A.MemberAccessNode) or node.member not in members:
            return False
        root = node.object_expr
        while isinstance(root, (A.MemberAccessNode, A.ArrayAccessNode)):
            root = (
                root.object_expr
                if isinstance(root, A.MemberAccessNode)
                else root.array_expr
            )
        return isinstance(root, A.IdentifierNode) and root.name in objects

    def points_into_member(node):
        while isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-"):
            node = node.left
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            node = node.operand
            return isinstance(node, A.ArrayAccessNode) and is_member_array(
                node.array_expr
            )
        return is_member_array(node)

    walking = {
        node.name
        for node in variables
        if node.name in pointers and points_into_member(node.initial_value)
    } | {
        node.target.name
        for node in nodes
        if isinstance(node, A.AssignmentNode)
        and isinstance(node.target, A.IdentifierNode)
        and node.target.name in pointers
        and points_into_member(node.value)
    }

    def is_walking(node):
        return isinstance(node, A.IdentifierNode) and node.name in walking

    for node in nodes:
        if isinstance(node, A.BinaryOpNode):
            if node.operator in _POINTER_OPERATORS and any(
                is_walking(side) or is_member_array(side)
                for side in (node.left, node.right)
            ):
                return True
        elif isinstance(node, A.AssignmentNode):
            if is_walking(node.target):
                return True
        elif isinstance(node, A.UnaryOpNode):
            if any(step in node.operator for step in _STEPS) and is_walking(
                node.operand
            ):
                return True
    return False
