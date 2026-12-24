"""The parts of a Metal argument buffer that an expression selects, for :mod:`.metal_argument_buffers`.

An argument buffer is a tree: a struct with data members, resources and structs of its own, any of them in arrays.
``params.habitats[k].diffuse`` walks it member by member. A :class:`Place` is one position on such a walk: the buffer it
starts from, the members it went through, and the indices it used on the way. The same place can have several names,
because a helper function gives its parameter another one, so every function has its own table of names.
"""

from __future__ import annotations

from typing import NamedTuple

from .. import ast as A
from .hub_types import call_name, iter_structs
from .opaque_structs import _is_opaque, _literal_int, _split, _type_name

__all__ = ["ArgumentStructs", "Leaf", "Place", "Places", "Resource"]


class Resource(NamedTuple):
    """A texture, sampler or buffer pointer that an argument buffer holds, reached through ``path``."""

    path: tuple  # The member names from the struct of the buffer to the resource.
    base: object  # The type of one resource.
    outer: tuple  # The sizes of the arrays of structs crossed on the way.
    sizes: tuple  # The sizes of the array the member itself is.
    is_pointer: bool
    is_constant: bool  # Whether the pointer only reads what it points to.
    layout: tuple  # The ``@buffer_layout`` attribute of the elements it points to, if the member has one.

    @property
    def name(self):
        return "_".join(self.path)


class Place(NamedTuple):
    """An argument buffer, a struct in it, or an array of either."""

    origin: object
    path: tuple = ()
    indices: tuple = ()
    pending: tuple = ()  # The sizes of the arrays that no index has selected from yet.


class Leaf(NamedTuple):
    """A resource that an expression selects, with the indices of every array it went through."""

    origin: object
    resource: Resource
    indices: tuple


def _attributes(member, name):
    return [
        attribute
        for attribute in getattr(member, "attributes", None) or []
        if str(getattr(attribute, "name", attribute)) == name
    ]


def _is_constant(member, pointer):
    """Whether the pointer that ``member`` holds points to constant data."""
    return (
        bool(_attributes(member, "const"))
        or str(pointer.address_space or "") == "constant"
        or not pointer.is_mutable
    )


class ArgumentStructs:
    """The structs of a program that hold a resource, in a member or in a struct of theirs."""

    def __init__(self, program):
        self.structs = {
            s.name: s for s in iter_structs(program) if isinstance(s, A.StructNode)
        }
        self._resources = {}

    def members(self, name):
        return [
            member
            for member in getattr(self.structs.get(name), "members", None) or []
            if hasattr(member, "member_type")
        ]

    def resources(self, name):
        """The :class:`Resource` tuples that struct ``name`` holds."""
        found = self._resources.get(name)
        if found is None:
            self._resources[name] = found = []
            for member in self.members(name):
                base, sizes = _split(member.member_type)
                sizes = tuple(sizes)
                if isinstance(base, A.PointerType) or _is_opaque(base):
                    pointer = isinstance(base, A.PointerType)
                    constant = pointer and _is_constant(member, base)
                    layout = tuple(_attributes(member, "buffer_layout"))
                    path = (member.name,)
                    found.append(
                        Resource(path, base, (), sizes, pointer, constant, layout)
                    )
                    continue
                for inner in self.resources(_type_name(base)):
                    path = (member.name, *inner.path)
                    found.append(
                        inner._replace(path=path, outer=(*sizes, *inner.outer))
                    )
        return found

    def holds(self, type_node):
        """The name of the struct with resources that ``type_node`` is or refers to, or ``None``."""
        if isinstance(type_node, A.ReferenceType):
            type_node = type_node.referenced_type
        elif isinstance(type_node, A.PointerType):
            type_node = type_node.pointee_type
        name = _type_name(type_node)
        return name if name in self.structs and self.resources(name) else None

    def nested(self, name, member):
        """``(struct, array sizes)`` of a member that is a struct with resources, or ``None``."""
        for candidate in self.members(name):
            if candidate.name == member:
                base, sizes = _split(candidate.member_type)
                if _type_name(base) in self.structs and self.holds(base):
                    return _type_name(base), tuple(sizes)
        return None

    def has_data(self, name):
        """Whether anything of struct ``name`` stays in a buffer."""
        for member in self.members(name):
            base, _sizes = _split(member.member_type)
            if isinstance(base, A.PointerType) or _is_opaque(base):
                continue
            if not self.holds(base) or self.has_data(_type_name(base)):
                return True
        return False


class Places:
    """What the expressions of one function select, by the names it has for argument buffers."""

    def __init__(self, structs, names):
        self.structs, self.names = structs, names

    def struct(self, place):
        """The struct at ``place``."""
        name = place.origin.struct
        for member in place.path:
            name = self.structs.nested(name, member)[0]
        return name

    def place(self, expr):
        """The :class:`Place` that ``expr`` names, or ``None``."""
        if isinstance(expr, A.IdentifierNode):
            return self.names.get(expr.name)
        if isinstance(expr, A.ArrayAccessNode):
            return self._element(expr.array_expr, expr.index_expr)
        if isinstance(expr, A.FunctionCallNode) and call_name(expr) == "buffer_load":
            if len(expr.arguments or []) == 2:
                return self._element(*expr.arguments)
            return None
        if isinstance(expr, A.UnaryOpNode) and not getattr(expr, "is_postfix", False):
            if str(expr.operator) == "*":
                return self._element(expr.operand, _zero())
            return None
        parent, member = self._member(expr)
        if parent is None:
            return None
        nested = self.structs.nested(self.struct(parent), member)
        if nested is None:
            return None
        return parent._replace(path=(*parent.path, member), pending=nested[1])

    def _element(self, array, index):
        place = self.place(array)
        if place is None or not place.pending:
            return None
        return place._replace(
            indices=(*place.indices, index), pending=place.pending[1:]
        )

    def _member(self, expr):
        """``(place of the struct, member name)`` where ``expr`` selects a member of a struct with resources."""
        if isinstance(expr, A.PointerAccessNode):
            place, member = self._element(expr.pointer_expr, _zero()), expr.member
        elif isinstance(expr, A.MemberAccessNode):
            place, member = self.place(expr.object_expr), expr.member
        else:
            return None, None
        return (None, None) if place is None or place.pending else (place, member)

    def leaf(self, expr):
        """The :class:`Leaf` that ``expr`` selects, with as many indices as it gives, or ``None``."""
        parent, member = self._member(expr)
        if parent is not None:
            path = (*parent.path, member)
            resource = parent.origin.resources.get(path)
            return resource and Leaf(parent.origin, resource, parent.indices)
        if isinstance(expr, A.ArrayAccessNode):
            leaf = self.leaf(expr.array_expr)
            if leaf is not None:
                own = len(leaf.indices) - leaf.origin.depth - len(leaf.resource.outer)
                if own < len(leaf.resource.sizes):
                    return leaf._replace(indices=(*leaf.indices, expr.index_expr))
        return None

    def is_data(self, expr):
        """Whether ``expr`` selects a member that stays in the buffer."""
        parent, _member = self._member(expr)
        return (
            parent is not None and self.leaf(expr) is None and self.place(expr) is None
        )


def _zero():
    return A.LiteralNode(0, A.PrimitiveType("int"))


def extent(sizes):
    """The number of elements in an array of the constant ``sizes``, or ``None``."""
    total = 1
    for size in sizes:
        length = _literal_int(size)
        if length is None:
            return None
        total *= length
    return total
