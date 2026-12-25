"""The structs that hold the data of a Metal argument buffer once its resources are separate.

A struct that only argument buffers use loses its resource members. One that another declaration still names stays as
it is, and the buffers take a copy of it named ``<struct>_data``.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .hub_types import call_name
from .opaque_structs import _split, _type_name
from .rewrite import child_slots, get_child

__all__ = ["ArgumentBufferData"]

_TYPE_FIELDS = (
    "var_type",
    "param_type",
    "return_type",
    "const_type",
    "member_type",
    "target_type",
    "constructor_type",
    "binding_type",
)


def _type_names(type_node):
    """Every named type ``type_node`` mentions, through arrays, pointers, references and generics."""
    stack = [type_node]
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, (str, int)):
            continue
        if isinstance(node, A.NamedType):
            yield str(node.name)
            stack.extend(node.generic_args or [])
            continue
        for field in ("element_type", "pointee_type", "referenced_type", "base_type"):
            child = getattr(node, field, None)
            if isinstance(child, A.TypeNode):
                stack.append(child)


def _renamed(type_node, names):
    """``type_node`` with the struct it holds, points to or refers to under its new name."""
    if isinstance(type_node, A.NamedType) and not type_node.generic_args:
        name = str(type_node.name)
        return A.NamedType(names[name]) if name in names else type_node
    renamed = copy.copy(type_node)
    if isinstance(type_node, A.NamedType):
        renamed.generic_args = [_renamed(a, names) for a in type_node.generic_args]
        return renamed
    for field in ("element_type", "pointee_type", "referenced_type"):
        child = getattr(type_node, field, None)
        if isinstance(child, A.TypeNode):
            setattr(renamed, field, _renamed(child, names))
    return renamed


class ArgumentBufferData:
    """Separates the data of the argument buffers of one program from their resources."""

    def __init__(self, program, structs, unique):
        self.program, self.structs, self.unique = program, structs, unique

    def reduce(self, typed):
        """Give each ``(declaration, type field, struct)`` of ``typed`` the data of its struct."""
        moved = []
        for _node, _field, struct in typed:
            self._collect(struct, moved)
        used = self._other_uses({id(node) for node, _field, _struct in typed}, moved)
        names = {struct: struct for struct in moved}
        for struct in moved:
            if struct in used and self.structs.has_data(struct):
                names[struct] = self.unique(f"{struct}_data")
        # The members of every struct are read before any struct loses one.
        members = {struct: self._data_members(struct, names) for struct in moved}
        for struct in moved:
            self._replace(struct, names[struct], members[struct], struct in used)
        for node, field, _struct in typed:
            declared = _renamed(getattr(node, field), names)
            setattr(node, field, declared)
            if field == "var_type":
                node.vtype = declared

    def _collect(self, struct, moved):
        """Add ``struct`` and the structs with resources it holds to ``moved``."""
        if struct in moved:
            return
        for member in self.structs.members(struct):
            nested = self.structs.nested(struct, member.name)
            if nested is not None:
                self._collect(nested[0], moved)
        moved.append(struct)

    def _other_uses(self, handled, moved):
        """The structs that a declaration other than ``handled`` and the members of ``moved`` mentions."""
        nodes = [self.structs.structs[struct] for struct in moved]
        skipped = handled | {id(node) for node in nodes}
        found = set()
        stack = [self.program]
        while stack:
            node = stack.pop()
            if id(node) not in skipped:
                for field in _TYPE_FIELDS:
                    value = getattr(node, field, None)
                    if isinstance(value, A.TypeNode):
                        found.update(_type_names(value))
                if isinstance(node, A.FunctionCallNode):
                    found.add(call_name(node))
                stack.extend(get_child(node, f, k) for f, k in child_slots(node))
            elif id(node) in handled:
                stack.extend(get_child(node, f, k) for f, k in child_slots(node))
        for struct in reversed(moved):
            if struct in found:
                for member in self.structs.members(struct):
                    found.update(_type_names(member.member_type))
        return found

    def _data_members(self, struct, names):
        """Copies of the members of ``struct`` that stay in a buffer."""
        resources = {
            resource.path[0]
            for resource in self.structs.resources(struct)
            if len(resource.path) == 1
        }
        kept = []
        for member in self.structs.members(struct):
            base, _sizes = _split(member.member_type)
            name = _type_name(base)
            if member.name in resources or (
                name in names and not self.structs.has_data(name)
            ):
                continue
            member = copy.copy(member)
            member.member_type = _renamed(member.member_type, names)
            kept.append(member)
        return kept

    def _replace(self, struct, name, members, is_used):
        """Declare the data of ``struct`` as ``name``, in place of the struct where nothing else uses it."""
        original = self.structs.structs[struct]
        structs = list(getattr(self.program, "structs", None) or [])
        position = next(
            (i for i, node in enumerate(structs) if node is original), len(structs)
        )
        if is_used:
            if members:
                structs.insert(position + 1, A.StructNode(name, members))
        elif members:
            kept = {member.name: member for member in members}
            original.members = [
                kept.get(member.name) if hasattr(member, "member_type") else member
                for member in original.members
                if not hasattr(member, "member_type") or member.name in kept
            ]
        else:
            del structs[position : position + 1]
        self.program.structs = structs
