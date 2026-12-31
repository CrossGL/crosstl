"""The braces that ``array<T, N>`` has around its elements in Metal, and those of a matrix's columns.

``metal::array`` is a structure with one member, the C array, so Metal programs often write the braces of both:
``array<int, 3> a = {{1, 2, 3}};``. C++ lets a program leave the inner pair out (``{1, 2, 3}``, [dcl.init.aggr]/15).
CrossGL has one kind of array and one pair of braces, so the importer drops the inner pair, also in members of
structures and in arrays of arrays.

``float2x2 m = {{1, 2}, {3, 4}}`` calls the matrix's constructor with two vectors ([over.match.list]/1). CrossGL's braces
stand for arrays and structures, so each column is written as a vector: ``mat2(vec2(1, 2), vec2(3, 4))``.
"""

from __future__ import annotations

import re

from ..common_ast import InitializerListNode, VectorConstructorNode
from .array_members import strip_type_qualifiers

__all__ = ["matrix_columns", "without_array_braces"]

_ARRAY_SUFFIX = re.compile(r"(?:\s*\[[^\[\]]*\])+\s*$")


def matrix_columns(codegen, elements, metal_type):
    """``elements``, the arguments of a ``metal_type``, with braces as vectors where that is a matrix."""
    if not any(
        isinstance(element, InitializerListNode) and element.elements
        for element in elements
    ):
        return elements
    matrix = codegen.metal_matrix_type_parts(metal_type)
    if matrix is None:
        return elements
    columns = []
    for element in elements:
        if isinstance(element, InitializerListNode) and element.elements:
            location = getattr(element, "source_location", None)
            element = VectorConstructorNode(
                f"{matrix[0]}{matrix[2]}", list(element.elements)
            )
            element.source_location = location
        columns.append(element)
    return columns


def without_array_braces(codegen, node, metal_type, dimensions=0):
    """The initializer list ``node`` of a ``metal_type`` with one pair of braces for each array.

    ``dimensions`` counts the C array dimensions of the declaration around the type, 1 for ``array<int, 3> a[2]``.
    """
    if not isinstance(node, InitializerListNode) or not metal_type:
        return node
    if getattr(node, "has_plain_braces", False):
        return node
    # The type of a structure's member has the extents of its C array at the end: ``float2x2[2]``.
    suffix = _ARRAY_SUFFIX.search(str(metal_type))
    if suffix is not None:
        metal_type = str(metal_type)[: suffix.start()]
        dimensions += suffix.group().count("[")
    elements = list(node.elements)
    if not dimensions:
        elements = matrix_columns(codegen, elements, metal_type)
    if dimensions:
        types = [metal_type] * len(elements)
    else:
        resolved = codegen.resolve_type_alias(strip_type_qualifiers(metal_type))
        parts = codegen.metal_array_type_parts(resolved)
        if parts is not None:
            elements = _own_elements(codegen, elements, parts[1])
            types = [parts[0]] * len(elements)
        else:
            members = codegen.struct_member_types.get(
                codegen.normalized_metal_type(resolved), {}
            )
            types = list(members.values())
    inner = max(dimensions - 1, 0)
    elements[: len(types)] = [
        _matrix_value(
            codegen,
            without_array_braces(codegen, element, element_type, inner),
            None if inner else element_type,
        )
        for element, element_type in zip(elements, types)
    ]
    plain = InitializerListNode(elements)
    plain.source_location = getattr(node, "source_location", None)
    plain.has_plain_braces = True
    return plain


def _matrix_value(codegen, node, metal_type):
    """The braces of a matrix inside other braces as a call of its constructor."""
    if (
        not isinstance(node, InitializerListNode)
        or not node.elements
        or not metal_type
        or codegen.metal_matrix_type_parts(metal_type) is None
    ):
        return node
    value = VectorConstructorNode(strip_type_qualifiers(metal_type), node.elements)
    value.source_location = getattr(node, "source_location", None)
    return value


def _own_elements(codegen, elements, extent):
    if len(elements) != 1 or not isinstance(elements[0], InitializerListNode):
        return elements
    inner = list(elements[0].elements)
    count = codegen.evaluate_concrete_array_extent(extent)
    return elements if isinstance(count, int) and len(inner) > count else inner
