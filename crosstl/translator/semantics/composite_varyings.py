"""The columns and elements of the matrices and arrays that a stage interface holds.

Metal links scalars and vectors only, so its generator splits a matrix or an array of an interface structure:
``float3x3 frame`` becomes ``frame_0``, ``frame_1`` and ``frame_2``. It assembles them again for a read, which leaves
nothing to write to::

    o.frame[1].x = 2.0;    // float3x3(o.frame_0, o.frame_1, o.frame_2)[1].x = 2.0: not a place
    o.lights[i].y = 1.0;   // a call that returns lights_0 or lights_1

:func:`structures_used_whole` finds the structures whose parts the generator cannot name everywhere.
:mod:`.nested_stage_interfaces` then keeps them for the functions, and gives the entry points one with the parts
(:func:`composite_parts`), as it does for nested structures.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, clone, get_child
from .stage_varyings import (
    builtin,
    explicit_location,
    int_literal,
    literal_int,
    member_type,
    semantic,
)

__all__ = ["composite_parts", "structures_used_whole"]

_INDEXED = re.compile(r"([A-Za-z_][A-Za-z0-9_]*?)([0-9]*)")
_OUTPUTS = frozenset({"out", "inout"})


def _shape(kind):
    """The indices of the columns and elements of ``kind`` with the type of each, or ``None``."""
    if isinstance(kind, A.MatrixType):
        column = A.VectorType(kind.element_type, kind.rows)
        return [((i,), column) for i in range(int(kind.cols))]
    if not isinstance(kind, A.ArrayType):
        return [((), kind)]
    count = literal_int(kind.size)
    inner = _shape(kind.element_type)
    if not count or inner is None:
        return None
    return [((i, *rest), part) for i in range(count) for rest, part in inner]


def _composites(struct):
    """``name -> parts`` of the members of ``struct`` that take several varyings."""
    found = {}
    for member in struct.members or []:
        parts = _parts(member)
        if parts is not None:
            is_array = isinstance(member_type(member), A.ArrayType)
            found[member.name] = _Parts(parts, is_array)
    return found


def _parts(member):
    kind = member_type(member)
    if not isinstance(kind, (A.MatrixType, A.ArrayType)):
        return None
    if builtin(member) is not None and _color(member) is None:
        return None
    return _shape(kind)


def _color(member):
    """The attribute that makes ``member`` a fragment output, and the index of that output, or ``None``."""
    for attribute in member.attributes or []:
        arguments = attribute.arguments or []
        if attribute.name == "gl_FragColor" and not arguments:
            return attribute, 0
        if attribute.name == "gl_FragData" and len(arguments) == 1:
            index = literal_int(arguments[0])
            if index is not None:
                return attribute, index
    return None


def _root(node):
    """The first composite place under the subscripts and members of ``node``: the member itself, and its subscript."""
    step = None
    while True:
        if isinstance(node, A.ArrayAccessNode):
            node, step = node.array_expr, node
        elif isinstance(node, A.MemberAccessNode):
            if step is None or isinstance(step, A.ArrayAccessNode):
                yield node, step
            node, step = node.object_expr, node
        else:
            return


class _Uses:
    """Whether the generator can name the parts of the members ``composites`` in every function."""

    def __init__(self, program, composites):
        self.composites = composites
        self.outputs = {}
        for function in iter_functions(program):
            for index, parameter in enumerate(function.parameters or []):
                if _OUTPUTS & {str(q).lower() for q in parameter.qualifiers or []}:
                    self.outputs.setdefault(function.name, set()).add(index)

    def is_hard(self, node, parent=None):
        if isinstance(node, A.MemberAccessNode) and node.member in self.composites:
            kind = self.composites[node.member]
            if len(kind[0][0]) > 1:
                return True  # An array of matrices or of arrays.
            subscript = isinstance(parent, A.ArrayAccessNode)
            subscript = subscript and parent.array_expr is node
            if not subscript and self._is_array(node.member):
                return True
        if isinstance(node, A.AssignmentNode) and self._writes_part(
            node.target, node.operator
        ):
            return True
        if (
            isinstance(node, A.UnaryOpNode)
            and str(node.operator) in ("++", "--")
            and self._writes_part(node.operand, "++")
        ):
            return True
        if isinstance(node, A.FunctionCallNode):
            name = getattr(node.function, "name", None)
            for index in self.outputs.get(name, ()):
                if index < len(node.arguments) and self._writes_part(
                    node.arguments[index], "&"
                ):
                    return True
        return any(
            self.is_hard(child, node)
            for field, key in child_slot_list(node)
            if isinstance(child := get_child(node, field, key), A.ASTNode)
        )

    def _is_array(self, name):
        return self.composites[name].is_array

    def _writes_part(self, place, operator):
        for member, subscript in _root(place):
            if member.member not in self.composites:
                continue
            if self._is_array(member.member):
                return subscript is None or literal_int(subscript.index_expr) is None
            return subscript is not None or operator != "="
        return False


class _Parts(list):
    def __init__(self, parts, is_array):
        super().__init__(parts)
        self.is_array = is_array


def _attributes(member, offset):
    """The attributes of part ``offset`` of ``member``: the next location, index of a semantic, or colour."""
    if not offset:
        return list(member.attributes or [])
    color, first = _color(member) or (None, explicit_location(member))
    found = []
    for attribute in member.attributes or []:
        name, arguments = str(attribute.name), attribute.arguments or []
        if attribute is color or name.lower() == "location":
            name = "gl_FragData" if attribute is color else name
            attribute = A.AttributeNode(name, [int_literal(first + offset)])
        elif name in ("row_major", "column_major"):
            continue
        elif not arguments and name == semantic(member):
            base, index = _INDEXED.fullmatch(name).groups()
            attribute = A.AttributeNode(f"{base}{int(index or 0) + offset}")
        found.append(attribute)
    return found


def composite_parts(member, attributes):
    """``(index, member)`` for each column or element of ``member`` with ``attributes``; ``None`` for a single value."""
    whole = A.StructMemberNode(
        member.name, clone(member_type(member)), attributes=attributes
    )
    parts = _parts(whole)
    if parts is None:
        return None
    return [
        (
            index,
            A.StructMemberNode(
                "_".join([member.name, *map(str, index)]),
                clone(kind),
                attributes=_attributes(whole, offset),
            ),
        )
        for offset, (index, kind) in enumerate(parts)
    ]


def structures_used_whole(program, structs) -> set:
    """The names of those of ``structs`` with a matrix or an array whose parts Metal output cannot name everywhere."""
    found = set()
    for struct in structs:
        composites = _composites(struct)
        if not composites:
            continue
        uses = _Uses(program, composites)
        if any(
            uses.is_hard(function.body)
            for function in iter_functions(program)
            if isinstance(function.body, A.BlockNode)
        ):
            found.add(struct.name)
    return found
