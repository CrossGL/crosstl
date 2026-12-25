"""Entry-input members naming a built-in the stage does not have.

An HLSL struct shared by two stages carries the semantics of both: a vertex output struct read as the pixel input
keeps ``[[vk::builtin("PointSize")]] float size : PSIZE``. SPIR-V has no ``PointSize`` input in a fragment shader
(Vulkan's ``VUID-PointSize-PointSize-04314``), so the member cannot become an interface variable there. When no
function of the program reads a member of that name (``out.size = 4.0`` in the vertex stage only writes one), the
member's value cannot be observed and the entry's copy
of the struct takes an undefined value for it; a member that is read is still refused by the emitter. The member of
that name of another structure (``uniforms.size``) is another member.
"""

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
from ..semantics.hub_types import iter_structs
from ..semantics.rewrite import child_slots, get_child

__all__ = ["unread_unavailable_builtin_input"]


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


def _reads_member(program, name, struct):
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


def unread_unavailable_builtin_input(
    emitter, program, execution_model, node, type_id, member_name, struct
):
    """Whether member ``member_name`` of entry input ``struct`` names a built-in ``execution_model`` lacks and nothing reads it."""
    if program is None or execution_model is None or node is None:
        return False
    semantic = emitter.entry_point_interface_semantic(
        execution_model, "Input", node, type_id, member_name
    )
    info = emitter.stage_builtin_info(str(semantic)) if semantic is not None else None
    if info is None or execution_model in info[3]:
        return False
    return not _reads_member(program, member_name, struct)
