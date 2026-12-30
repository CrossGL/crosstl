"""Writes to a mesh output whose structure is replaced by one without nested structures, matrices or arrays.

``v[i].a.uv = uv; v[i].a = attributes; v[i] = vertex;`` name members of an output whose structure holds another one.
:func:`name_flat_members` writes the same through the members of the flat structure that
:meth:`.nested_stage_interfaces.StageInterfaces.flat_struct` made::

    v[i].uv = uv;
    v[i].uv = attributes.uv; v[i].normal = attributes.normal;
    v[i].uv = vertex.a.uv; v[i].normal = vertex.a.normal; v[i].position = vertex.position;
"""

from __future__ import annotations

from .. import ast as A
from .mesh_element_writes import is_element, slots_under
from .nested_stage_interfaces import assign, member_place
from .rewrite import clone, is_pure, set_child
from .stage_varyings import literal_int, member_type, type_name

__all__ = ["name_flat_members"]

_STATEMENT_FIELDS = frozenset({"statements", "body", "then_branch", "else_branch"})


class _NoPart(Exception):
    """A use that names no fixed member of the flat structure, and is no store either."""


def name_flat_members(function, parameter, structs, flat, places, fresh) -> bool:
    """Give the output ``parameter`` of ``function`` the structure ``flat``, whose members stand for ``places``.

    Returns ``False``, and changes nothing, where a use of the output is more than a member or a store: a subscript
    that is only known later chooses between members, or a function takes a nested structure.
    """
    body, name = function.body, parameter.name
    parents = {
        id(node): (parent, field, key) for parent, field, key, node in slots_under(body)
    }
    parts = _Parts(parameter.param_type.element_type, structs, places)
    members, stores, elements = [], [], set()
    try:
        for *_slot, node in slots_under(body):
            if is_element(node, name):
                elements.add(id(node.array_expr))
                place, path = _place(node, parents, parts)
                if path in parts.names:
                    members.append((node, place, parts.names[path]))
                else:
                    stores.append((node, *_statement(place, parents), path))
            elif (
                isinstance(node, A.IdentifierNode)
                and node.name == name
                and id(node) not in elements
            ):
                return False
    except _NoPart:
        return False
    for element, place, member in members:
        set_child(*parents[id(place)], A.MemberAccessNode(element, member))
    for element, statement, assignment, path in stores:
        block = _member_stores(element, assignment.value, parts, path, fresh)
        set_child(*parents[id(statement)], block)
    parameter.param_type = A.ArrayType(A.NamedType(flat), parameter.param_type.size)
    return True


class _Parts:
    """The members of a flat structure by the ``places`` they have in the declared one."""

    def __init__(self, kind, structs, places):
        self.kind, self.structs, self.places = kind, structs, places
        self.names = {tuple(place): flat for flat, place, _count in places}
        self.prefixes = {path[:end] for path in self.names for end in range(len(path))}

    def type_at(self, path):
        kind = self.kind
        for step in path:
            if isinstance(kind, A.ArrayType):
                kind = kind.element_type
            else:
                members = self.structs[type_name(kind)].members
                kind = next(member_type(each) for each in members if each.name == step)
        return clone(kind)

    def under(self, path):
        """``(flat member, the rest of its place, its elements)`` of the members at ``path``."""
        for flat, place, count in self.places:
            if tuple(place[: len(path)]) == path:
                yield flat, place[len(path) :], count


def _place(element, parents, parts):
    """The longest place around ``element`` that is a member of the flat structure or holds some, and its path."""
    place, path = element, ()
    while path not in parts.names:
        parent, field, _key = parents[id(place)]
        if isinstance(parent, A.MemberAccessNode) and field == "object_expr":
            step = parent.member
        elif isinstance(parent, A.ArrayAccessNode) and field == "array_expr":
            step = literal_int(parent.index_expr)
        else:
            break
        place, path = parent, (*path, step)
        if path not in parts.names and path not in parts.prefixes:
            raise _NoPart
    return place, path


def _statement(place, parents):
    """The statement that stores a value in the whole of ``place``, and its assignment."""
    assignment, field, _key = parents[id(place)]
    if (
        not isinstance(assignment, A.AssignmentNode)
        or field != "target"
        or assignment.operator != "="
    ):
        raise _NoPart
    statement = assignment
    holder, field, _key = parents[id(statement)]
    if isinstance(holder, A.ExpressionStatementNode):
        statement = holder
    elif field not in _STATEMENT_FIELDS:
        raise _NoPart
    return statement, assignment


def _member_stores(element, value, parts, path, fresh):
    """A block that stores each member of ``value`` in the flat member of ``element`` that stands for it."""
    statements, index = [], element.index_expr
    if not isinstance(value, A.IdentifierNode):
        local = fresh("mesh_value")
        statements.append(A.VariableNode(local, parts.type_at(path), value))
        value = A.IdentifierNode(local)
    if not is_pure(index):
        local = fresh("mesh_index")
        statements.append(A.VariableNode(local, A.PrimitiveType("uint"), index))
        index = A.IdentifierNode(local)
    for flat, place, count in parts.under(path):
        for number in [None] if count is None else range(count):
            output = A.ArrayAccessNode(clone(element.array_expr), clone(index))
            target = A.MemberAccessNode(output, flat)
            source = member_place(value.name, place)
            if number is not None:
                target, source = (
                    A.ArrayAccessNode(
                        each, A.LiteralNode(number, A.PrimitiveType("int"))
                    )
                    for each in (target, source)
                )
            statements.append(assign(target, source))
    return A.BlockNode(statements)
