"""Slang's initializer lists for structures, vectors, matrices and arrays, read as slangc reads them.

slangc v2026.20 tries the values of ``S v = { a, b }`` as the arguments of a constructor first, one for each member of
``S``. A scalar then fills every component of the vector or matrix it meets, and the members without a value keep their
defaults: for ``struct A { float2 y; int x; }``, ``A v = {1, 2}`` is ``y = (1, 1), x = 2``. Only when a value converts
to its member in no way, or there are more values than members, are the values handed out one component at a time, so
``{1, 2, 3}`` is ``y = (1, 2), x = 3``. The rows of a matrix take values in the same two ways, an array only in the
second. ``S(a, b)`` and ``(S)a`` read their values like the list ``{ a, b }``.

HLSL and CrossGL always hand out components. The importer therefore writes the lists out whose meaning differs, and
leaves the others as they are.
"""

from __future__ import annotations

from .slang_expression_types import matrix_parts
from .slang_object_nodes import ObjectProblem, node_name, nodes_below
from .slang_type_names import array_element, vector_parts
from .slang_type_queries import has_three_components
from .SlangAst import (
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    VectorConstructorNode,
)

__all__ = ["ListImport", "needs_member_values"]


def needs_member_values(structs, declarations):
    """Whether a value is written as a list, or a structure made of fewer values than it has members (``(S)1``).

    The size of a vector of three components, which CrossGL leaves open, is looked up at the same time.
    """
    members = {struct.name: len(struct.members) for struct in structs}
    for node in nodes_below(declarations):
        if isinstance(node, InitializerListNode):
            if node.elements:
                return True
        elif isinstance(node, CastNode):
            if members.get(node.target_type, 0) > 1 and str(node.expression) != "0":
                return True
        elif isinstance(node, FunctionCallNode):
            if 0 < len(node.args) < members.get(node.name, 0):
                return True
            if (
                node.name == "sizeof"
                and node.args
                and has_three_components(node_name(node.args[0]) or str(node.args[0]))
            ):
                return True
    return False


class ListImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    def is_plain(self, kind):
        """Whether ``kind`` is a number or a truth value, neither a vector nor anything larger."""
        return kind is not None and not (
            vector_parts(kind)
            or matrix_parts(kind)
            or array_element(kind)
            or self.struct_of(kind)
        )

    def size(self, item):
        """The number of components of the scalar or vector ``item``, and 0 for any other value."""
        found = self.type_of(item)
        parts = vector_parts(found)
        return int(parts[1]) if parts else int(self.is_plain(found))

    def converts(self, item, kind):
        """Whether slangc converts the value ``item`` to the member type ``kind``."""
        if isinstance(item, InitializerListNode):
            return True
        found = self.type_of(item)
        if found is None or found == self.resolved(kind):
            return True
        if self.struct_of(kind) is not None or array_element(kind) is not None:
            return False
        if self.is_plain(found):
            return True
        shape = matrix_parts(kind)
        if shape is not None:
            return (matrix_parts(found) or ())[1:] == shape[1:]
        return (vector_parts(found) or ())[1:] == (vector_parts(kind) or (None, ""))[1:]

    def takes_members(self, kind, elements):
        """Whether each of ``elements`` is the value of one member of the structure, or of one row of the matrix."""
        shape = matrix_parts(kind)
        if shape is not None:
            row = f"{shape[0]}{shape[2]}"
            return len(elements) <= int(shape[1]) and all(
                self.converts(item, row) for item in elements
            )
        struct = self.struct_of(kind)
        if struct is None or self.original_constructors(struct):
            return False
        fields = self.fields(struct)
        return len(elements) <= len(fields) and all(
            self.converts(item, self.member_type(member))
            for item, member in zip(elements, fields)
        )

    def fills_in_order(self, kind, elements):
        """Whether handing out the components of ``elements`` one after the other gives the same value."""
        kind = self.resolved(kind)
        lists = [item for item in elements if isinstance(item, InitializerListNode)]
        element = array_element(kind)
        if element is not None:
            shape = matrix_parts(element)
            if shape is not None and elements and not lists:
                sizes = {self.size(item) for item in elements}
                whole = len(elements) % (int(shape[1]) * int(shape[2])) == 0
                return sizes == {1} and whole or 0 in sizes
            return all(self.fills_in_order(element, item.elements) for item in lists)
        if vector_parts(kind):
            return not lists and (len(elements) != 1 or self.size(elements[0]) != 1)
        shape = matrix_parts(kind)
        if shape is not None:
            rows, columns = int(shape[1]), int(shape[2])
            if len(elements) > rows and not lists:
                return sum(self.size(item) for item in elements) == rows * columns
            return (
                not elements
                or [
                    (
                        sum(self.size(part) for part in item.elements)
                        if isinstance(item, InitializerListNode)
                        else self.size(item)
                    )
                    for item in elements
                ]
                == [columns] * rows
            )
        struct = self.struct_of(kind)
        if struct is None:
            return True
        members = [self.member_type(member) for member in self.fields(struct)]
        if any(self.holds_matrix(member) for member in members):
            return not elements
        if not self.takes_members(kind, elements):
            return not lists
        return all(
            (
                self.fills_in_order(member, item.elements)
                if isinstance(item, InitializerListNode)
                else not (vector_parts(member) and self.is_plain(self.type_of(item)))
            )
            for item, member in zip(elements, members)
        )

    def holds_matrix(self, kind, seen=()):
        kind = self.resolved(kind)
        element = array_element(kind)
        if element is not None:
            return self.holds_matrix(element, seen)
        struct = self.struct_of(kind)
        if struct is None or struct.name in seen:
            return matrix_parts(kind) is not None
        return any(
            self.holds_matrix(self.member_type(member), (*seen, struct.name))
            for member in self.fields(struct)
        )

    def filled(self, kind, item):
        """``item`` converted to ``kind``: a scalar fills every component, and a list is read on its own."""
        kind = self.resolved(kind)
        if isinstance(item, InitializerListNode):
            return self.from_list(kind, list(item.elements))
        shape = matrix_parts(kind)
        if self.is_plain(self.type_of(item)) and (vector_parts(kind) or shape):
            if shape is None:
                return VectorConstructorNode(kind, [self.expression(item)])
            return CastNode(kind, self.expression(item))
        return self.expression(item, kind)

    def from_rows(self, kind, items):
        """The matrix whose rows are ``items``; the rows that they leave out are zero."""
        scalar, rows, columns = matrix_parts(kind)
        row = f"{scalar}{columns}"
        values = [self.filled(row, item) for item in items]
        values += [CastNode(row, "0") for _ in range(int(rows) - len(values))]
        return VectorConstructorNode(kind, values)

    def from_list(self, kind, elements):
        """The value of type ``kind`` that a list of its own, ``elements``, stands for."""
        written = len(elements)
        kind = self.resolved(kind)
        shape = matrix_parts(kind)
        if written == 1 and not isinstance(elements[0], InitializerListNode):
            if self.type_of(elements[0]) == kind:
                return self.expression(elements[0], kind)
            if shape is not None and self.is_plain(self.type_of(elements[0])):
                return self.filled(kind, elements[0])
        if written and self.takes_members(kind, elements):
            if shape is not None:
                return self.from_rows(kind, elements)
            fields = self.fields(self.struct_of(kind))
            values = [
                self.filled(self.member_type(member), item)
                for item, member in zip(elements, fields)
            ]
            values += [
                self.part(self.member_type(member), [], member.value)
                for member in fields[written:]
            ]
            return self.made(FunctionCallNode(self.struct_of(kind).name, values))
        if written == 1 and vector_parts(kind):
            return self.filled(kind, elements[0])
        made = self.initialized(kind, elements)
        if elements:
            raise ObjectProblem(
                f"an initializer list with too many values for '{kind}'"
            )
        return made

    def components(self, kind, elements):
        """A vector or matrix that takes its components from the front of ``elements``."""
        shape = matrix_parts(kind)
        if shape is not None:
            row = f"{shape[0]}{shape[2]}"
            return VectorConstructorNode(
                kind, [self.part(row, elements) for _ in range(int(shape[1]))]
            )
        scalar, count = vector_parts(kind)
        values, left = [], int(count)
        while elements and left and not isinstance(elements[0], InitializerListNode):
            found = self.type_of(elements[0])
            size = 1 if self.is_plain(found) else int((vector_parts(found) or "99")[1])
            if size > left:
                break
            left -= size
            part = scalar if size == 1 else f"{scalar}{size}"
            values.append(self.expression(elements.pop(0), part))
        values += [CastNode(scalar, "0") for _ in range(left)]
        return VectorConstructorNode(kind, values)

    def is_shorter(self, found, kind):
        """Whether a value of type ``found`` is one of several that make up the vector or matrix ``kind``."""
        if matrix_parts(kind):
            return matrix_parts(found) is None
        whole, part = vector_parts(kind), vector_parts(found)
        return whole is not None and (
            self.is_plain(found) if part is None else int(part[1]) < int(whole[1])
        )
