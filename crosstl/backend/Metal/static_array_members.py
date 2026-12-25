"""Arrays that a structure declares as static constants, such as the transforms of a Winograd convolution.

::

    template <> struct Transforms<6, 3> {
      static constant constexpr const int SIZE = 8;
      static constant constexpr const float in[SIZE][SIZE] = {{1.0f, ...}, ...};
    };
    acc += Transforms<6, 3>::in[c][lane] * x[c];

A static scalar becomes its value where it is read. An array is one object ([class.static.data]) that a loop indexes,
so it becomes a constant of the program, ``Transforms_in``, and each name of the member names that constant. It
takes the place of the declaration that a program may repeat outside the structure, ``constant const float
Transforms<6, 3>::in[8][8];``.
"""

from __future__ import annotations

import copy
from typing import Any, Sequence

from ..common_ast import AssignmentNode, VariableNode

__all__ = ["hoist_static_array_members", "static_array_constant"]


def hoist_static_array_members(codegen: Any, ast: Any, structs: Sequence[Any]) -> None:
    """Move the static constant arrays of the concrete ``structs`` to the constants of ``ast``."""
    codegen.static_array_constants = {}
    hoisted = []
    redeclared = {
        item.name: codegen.sanitize_identifier(item.name)
        for item in ast.global_variables
        if isinstance(item, VariableNode) and "::" in str(item.name)
    }
    for struct in structs:
        if getattr(struct, "template_parameters", None):
            continue
        members = getattr(struct, "members", None) or []
        arrays = [member for member in members if _is_static_array(codegen, member)]
        if not arrays:
            continue
        owner = codegen.map_struct_name(struct.name)
        siblings = {
            member.name: f"{struct.name}::{member.name}"
            for member in members
            if isinstance(member, VariableNode)
            and codegen.is_compile_time_static_member(member)
        }
        for member in arrays:
            name = redeclared.get(
                f"{struct.name}::{member.name}", f"{owner}_{member.name}"
            )
            while name in codegen.struct_name_map.values() or any(
                name == getattr(item, "name", None) for item in ast.functions
            ):
                name += "_"
            codegen.static_array_constants[(owner, member.name)] = name
            constant = copy.copy(member)
            constant.name = name
            constant.default_value = None
            constant.qualifiers = ["constant"]
            constant.array_sizes = _qualified(member.array_sizes, siblings)
            hoisted.append(
                AssignmentNode(
                    constant, _qualified(member.default_value, siblings), "="
                )
            )
        struct.members = [member for member in members if member not in arrays]
    if hoisted:
        ast.global_variables = hoisted + [
            item for item in ast.global_variables if not _redeclares(codegen, item)
        ]


def _is_static_array(codegen: Any, member: Any) -> bool:
    return (
        isinstance(member, VariableNode)
        and bool(getattr(member, "array_sizes", None))
        and getattr(member, "default_value", None) is not None
        and codegen.is_compile_time_static_member(member)
    )


def _qualified(value: Any, siblings: dict[str, str]) -> Any:
    """A copy of ``value`` in which each sibling member is named with its structure."""
    if isinstance(value, (list, tuple)):
        return type(value)(_qualified(item, siblings) for item in value)
    if isinstance(value, str):
        return siblings[value] if value in siblings else value
    if not hasattr(value, "__dict__"):
        return value
    node = copy.copy(value)
    for key, item in vars(value).items():
        if key != "source_location" and not key.startswith("parent"):
            setattr(node, key, _qualified(item, siblings))
    return node


def _redeclares(codegen: Any, item: Any) -> bool:
    """Whether ``item`` is ``constant const float S::table[8];``, which repeats a member that has its value."""
    name = getattr(item, "name", None)
    return (
        isinstance(item, VariableNode)
        and isinstance(name, str)
        and static_array_constant(codegen, name) is not None
    )


def static_array_constant(codegen: Any, name: str) -> str | None:
    """The program constant that ``Owner::member`` names, or ``None`` when it is no hoisted array."""
    constants = getattr(codegen, "static_array_constants", None)
    if not constants:
        return None
    owner = codegen.static_struct_member_owner(name)
    if owner is None or owner[0] not in codegen.struct_name_map:
        return None
    return constants.get((codegen.map_struct_name(owner[0]), owner[1]))
