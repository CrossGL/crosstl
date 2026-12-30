"""The braces that ``array<T, N>`` has around its elements in Metal.

``metal::array`` is a structure with one member, the C array, so Metal programs often write the braces of both:
``array<int, 3> a = {{1, 2, 3}};``. C++ lets a program leave the inner pair out (``{1, 2, 3}``, [dcl.init.aggr]/15).
CrossGL has one kind of array and one pair of braces, so the importer drops the inner pair, also in members of
structures and in arrays of arrays.
"""

from __future__ import annotations

from ..common_ast import InitializerListNode
from .array_members import strip_type_qualifiers

__all__ = ["without_array_braces"]


def without_array_braces(codegen, node, metal_type, dimensions=0):
    """The initializer list ``node`` of a ``metal_type`` with one pair of braces for each array.

    ``dimensions`` counts the C array dimensions of the declaration around the type, 1 for ``array<int, 3> a[2]``.
    """
    if not isinstance(node, InitializerListNode) or not metal_type:
        return node
    if getattr(node, "has_plain_braces", False):
        return node
    elements = list(node.elements)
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
    elements[: len(types)] = [
        without_array_braces(codegen, element, element_type, max(dimensions - 1, 0))
        for element, element_type in zip(elements, types)
    ]
    plain = InitializerListNode(elements)
    plain.source_location = getattr(node, "source_location", None)
    plain.has_plain_braces = True
    return plain


def _own_elements(codegen, elements, extent):
    if len(elements) != 1 or not isinstance(elements[0], InitializerListNode):
        return elements
    inner = list(elements[0].elements)
    count = codegen.evaluate_concrete_array_extent(extent)
    return elements if isinstance(count, int) and len(inner) > count else inner
