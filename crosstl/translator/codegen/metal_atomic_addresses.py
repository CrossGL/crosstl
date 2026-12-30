"""Addresses of vector components for Metal.

MSL does not let a program take the address of a vector component ("address of vector element requested"), so neither
``&v[i].z`` nor an atomic on ``v[i].z`` or ``v[i][k]`` as ``reinterpret_cast<device atomic_uint*>(&v[i].z)`` can be
written. A vector's components are stored in order, one scalar after another, in both the natural and the packed vector
types (Metal Shading Language Specification, sections 2.2 and 2.2.3), so the component is addressed through the vector
instead: ``reinterpret_cast<device uint*>(&v[i]) + 2``.
"""

from __future__ import annotations

import re

from ..ast import ArrayAccessNode, MemberAccessNode

__all__ = ["metal_component_address", "metal_vector_component_address"]

_COMPONENTS = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}
_INTEGER_VECTOR = re.compile(r"(?:packed_)?(?:int|uint)([234])")
_VECTOR = re.compile(
    r"(?:packed_)?(bool|u?char|u?short|u?int|u?long|half|bfloat|float)([234])"
)


def _vector_address(codegen, vector):
    """The address of a vector as Metal text."""
    # A packed vector in buffer storage reads as a converted rvalue (``uint3(v[i])``); address the storage itself.
    layout_store = getattr(codegen, "metal_hlsl_layout_store_target", None)
    store = layout_store(vector) if layout_store is not None else None
    if store is not None and not store[1]:
        text = store[0]
    else:
        text = codegen.generate_expression(vector)
    return text if codegen.is_metal_address_expression(vector, text) else f"&{text}"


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
    address = _vector_address(codegen, vector)
    index = _index_text(codegen, index)
    return f"(reinterpret_cast<{address_space} {scalar_type}*>({address}) + {index})"


def _index_text(codegen, index):
    if isinstance(index, int):
        return str(index)
    text = codegen.generate_expression(index)
    return text if text.isalnum() else f"({text})"


def metal_component_address(codegen, target):
    """``&target`` as Metal text when ``target`` is one component of a vector (``v.z``, ``v[i]``), or ``None``."""
    if isinstance(target, MemberAccessNode):
        vector, index = target.object_expr, _COMPONENTS.get(str(target.member))
    elif isinstance(target, ArrayAccessNode):
        vector, index = target.array_expr, target.index_expr
    else:
        return None
    if index is None:
        return None
    vector_type = codegen.expression_result_type(vector)
    match = _VECTOR.fullmatch(codegen.map_type(vector_type) or "")
    if match is None:
        return None
    space = codegen.argument_address_space(vector)
    if space is None:
        return None
    readonly = codegen.metal_storage_pointer_reinterpret_source_is_readonly(
        vector, vector_type
    )
    const = "const " if readonly and space != "constant" else ""
    index = _index_text(codegen, index)
    address = f"({const}{space} {match.group(1)}*){_vector_address(codegen, vector)}"
    return f"({address})" if index == "0" else f"({address} + {index})"
