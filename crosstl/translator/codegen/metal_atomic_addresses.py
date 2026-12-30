"""Addresses of vector components for Metal atomics.

MSL does not let a program take the address of a vector component ("address of vector element requested"), so an
atomic on ``v[i].z`` or ``v[i][k]`` cannot be written as ``reinterpret_cast<device atomic_uint*>(&v[i].z)``. A
vector's components are stored in order, one scalar after another, in both the natural and the packed vector types
(Metal Shading Language Specification, sections 2.2 and 2.2.3), so the component is addressed through the vector
instead: ``reinterpret_cast<device uint*>(&v[i]) + 2``.
"""

from __future__ import annotations

import re

from ..ast import ArrayAccessNode, MemberAccessNode

__all__ = ["metal_vector_component_address"]

_COMPONENTS = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
_INTEGER_VECTOR = re.compile(r"(?:packed_)?(?:int|uint)([234])")


def metal_vector_component_address(codegen, target, address_space, scalar_type):
    """The address of ``target`` when it is one component of an integer vector, or ``None``."""
    if isinstance(target, MemberAccessNode):
        vector = target.object_expr
        index = _COMPONENTS.get(str(target.member))
    elif isinstance(target, ArrayAccessNode):
        vector = target.array_expr
        index = target.index_expr
    else:
        return None
    if index is None:
        return None
    mapped = codegen.map_type(codegen.expression_result_type(vector)) or ""
    match = _INTEGER_VECTOR.fullmatch(mapped)
    if match is None or isinstance(index, int) and index >= int(match.group(1)):
        return None
    if not isinstance(index, int):
        index = codegen.generate_expression(index)
        index = index if index.isalnum() else f"({index})"
    # A packed vector in buffer storage reads as a converted rvalue (``uint3(v[i])``); address the storage itself.
    layout_store = getattr(codegen, "metal_hlsl_layout_store_target", None)
    store = layout_store(vector) if layout_store is not None else None
    if store is not None and not store[1]:
        vector_expr = store[0]
    else:
        vector_expr = codegen.generate_expression(vector)
    if not codegen.is_metal_address_expression(vector, vector_expr):
        vector_expr = f"&{vector_expr}"
    return (
        f"(reinterpret_cast<{address_space} {scalar_type}*>({vector_expr}) + {index})"
    )
