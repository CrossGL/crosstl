"""Whether a program reads a member of one of its structures."""

from __future__ import annotations

from ..ast import (
    AssignmentNode,
    IdentifierNode,
    MemberAccessNode,
    NamedType,
    ParameterNode,
    ReferenceType,
    VariableNode,
)
from .hub_types import iter_structs
from .rewrite import child_slots, get_child

__all__ = ["reads_member"]


def _named_type(declared):
    """The name of a declared structure type, seen through a reference and a constant block."""
    while isinstance(declared, ReferenceType):
        declared = declared.referenced_type
    if isinstance(declared, NamedType) and declared.name == "ConstantBuffer":
        declared = (declared.generic_args or [None])[0]
    return declared.name if isinstance(declared, NamedType) else None


def _variables_of_other_structs(program, struct):
    """The names that every declaration in ``program`` gives a structure type other than ``struct``."""
    structs = {declared.name for declared in iter_structs(program)} - {struct}
    types = {}
    for node in program.walk():
        if isinstance(node, (VariableNode, ParameterNode)):
            declared = getattr(node, "param_type", None) or getattr(
                node, "var_type", None
            )
            types.setdefault(node.name, set()).add(_named_type(declared))
    return {name for name, declared in types.items() if declared <= structs}


def reads_member(program, name, struct):
    """Whether ``program`` reads member ``name`` of the structure called ``struct``.

    The member of that name of a variable whose type is another structure does not count.
    """
    others = None
    stack, seen = [program], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, MemberAccessNode) and node.member == name:
            if others is None:
                others = _variables_of_other_structs(program, struct)
            base = node.object_expr
            if not isinstance(base, IdentifierNode) or base.name not in others:
                return True
        if (
            isinstance(node, AssignmentNode)
            and node.operator == "="
            and isinstance(node.target, MemberAccessNode)
        ):
            # A plain store reads its value and the object it stores into, not the member.
            stack.extend((node.target.object_expr, node.value))
            continue
        stack.extend(get_child(node, field, key) for field, key in child_slots(node))
    return False
