"""Slang structures that inherit from a structure, ``struct Derived : Base { int d; }``.

The base becomes the first member, which is where slangc puts it, so that the bytes in buffers stay the same::

    struct Derived { Base inherited; int d; }

A member, method or property the derived structure lacks is reached through that member, and so is the value a function
with a parameter of the base type takes, which may write it.
"""

from __future__ import annotations

from .slang_object_nodes import ObjectProblem, reference
from .slang_type_names import split_generic
from .SlangAst import MemberAccessNode, MethodCallNode, VariableNode

__all__ = ["Inheritance", "inherits"]


def inherits(structs):
    """Whether one of ``structs`` names another as its base."""
    names = {struct.name for struct in structs}
    return any(
        split_generic(item)[0] in names
        for struct in structs
        for item in getattr(struct, "conformances", None) or []
    )


class Inheritance:
    """Methods of the importer in :mod:`.slang_object_import`."""

    def embed_bases(self, structs):
        """Make the base of each structure its first member."""
        named = {struct.name: struct for struct in structs}
        for struct in structs:
            conformances = getattr(struct, "conformances", None) or []
            bases = [item for item in conformances if split_generic(item)[0] in named]
            if not bases:
                continue
            if len(bases) > 1:
                raise ObjectProblem(f"the {len(bases)} bases of '{struct.name}'")
            if split_generic(bases[0])[0] == struct.name:
                raise ObjectProblem(f"'{struct.name}' as its own base")
            taken = {item.name for item in [*struct.members, *struct.methods]}
            member = VariableNode(
                bases[0], "inherited" if "inherited" not in taken else "inherited_"
            )
            member.is_base = True
            struct.members.insert(0, member)
            struct.conformances = [item for item in conformances if item != bases[0]]
            struct.base_name = split_generic(bases[0])[0]
        for struct in structs:
            seen, base = {struct.name}, getattr(struct, "base_name", None)
            while base is not None:
                if base in seen:
                    raise ObjectProblem(f"'{struct.name}' as its own base")
                seen.add(base)
                parent = named[base]
                # What the base conforms to, the derived structure conforms to.
                struct.conformances = [
                    *struct.conformances,
                    *(getattr(parent, "conformances", None) or []),
                ]
                struct.inherited_methods = {
                    *getattr(struct, "inherited_methods", ()),
                    *(method.name for method in parent.methods),
                }
                base = getattr(parent, "base_name", None)

    def base_member(self, struct):
        members = getattr(struct, "members", None) or []
        first = members[0] if members else None
        return first if getattr(first, "is_base", False) else None

    def bases(self, struct):
        """``(names of the members that lead there, structure)`` for each base of ``struct``."""
        path = []
        member = self.base_member(struct)
        while member is not None:
            path = [*path, member.name]
            struct = self.struct_of(self.member_type(member))
            yield path, struct
            member = self.base_member(struct)

    def declares(self, struct, name):
        name = split_generic(name)[0]
        return any(
            item.name == name for item in [*struct.members, *struct.methods]
        ) or name in (getattr(struct, "accessors", None) or {})

    def path_to(self, struct, name):
        """The members that lead to the base that declares ``name``: empty when ``struct`` does or nobody does."""
        if self.base_member(struct) is None or self.declares(struct, name):
            return []
        for path, base in self.bases(struct):
            if self.declares(base, name):
                return path
        return []

    def through_base(self, node):
        """Name the base in ``v.b`` or ``v.f()`` when it is the base of ``v`` that has the member."""
        struct = self.struct_of(self.container_element(self.type_of(node.object)))
        if struct is None:
            return
        name = node.method if isinstance(node, MethodCallNode) else node.member
        for member in self.path_to(struct, str(name)):
            node.object = MemberAccessNode(node.object, member)

    def named_base(self, name):
        """The part of the object that has the member ``name`` of a base, inside a method."""
        if self.receiver is None or any(name in scope for scope in self.scopes[1:]):
            return None
        return self.member_path(None, self.path_to(self.receiver, name))

    def member_path(self, node, path):
        for member in path:
            node = reference(member) if node is None else MemberAccessNode(node, member)
        return node

    def base_value(self, node, expected):
        """``node`` as a value of its base ``expected``."""
        struct = self.struct_of(expected)
        kind = self.struct_of(self.type_of(node)) if struct is not None else None
        if kind is None or kind is struct or self.base_member(kind) is None:
            return node
        for path, base in self.bases(kind):
            if base is struct:
                return self.member_path(node, path)
        return node
