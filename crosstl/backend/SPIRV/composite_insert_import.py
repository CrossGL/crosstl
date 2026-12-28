"""``OpCompositeInsert`` as the constructor of the whole value with one part replaced.

CrossGL has no expression that changes a part of a value, so the inserted object stands among the other parts, which
are read from the composite (SPIR-V 1.6, section 3.52.12). A chain of insertions that builds a value from
``OpUndef``, as optimizers write it, becomes one constructor.
"""

from __future__ import annotations

from ..common_ast import InitializerListNode
from .struct_result_import import constructed_element
from .VulkanAst import ArrayAccessNode, FunctionCallNode, MemberAccessNode

__all__ = ["composite_insert"]

_LANES = "xyzw"
# Each part of a longer array would be written out.
_MOST_PARTS = 64


def _parts(info, length_of):
    """The type ids of the parts of a composite type, or ``None`` for one that is not written out."""
    kind = info.get("kind")
    if kind == "struct":
        return list(info.get("member_types", []))
    if kind == "vector":
        return [info["component_type"]] * int(info["component_count"])
    if kind == "matrix":
        return [info["column_type"]] * int(info["column_count"])
    if kind == "array":
        length = length_of(info["length_id"])
        if length is not None and length <= _MOST_PARTS:
            return [info["element_type"]] * length
    return None


def _part(composite, info, index, member_name):
    """Part ``index`` of the value ``composite``."""
    if info["kind"] == "struct":
        if (
            isinstance(composite, FunctionCallNode)
            and composite.name == info.get("name")
            and len(composite.args) == len(info["member_types"])
        ):
            return composite.args[index]
        return MemberAccessNode(composite, member_name(index))
    if info["kind"] == "matrix":
        columns = getattr(composite, "args", None)
        if (
            isinstance(composite, FunctionCallNode)
            and composite.name == info.get("name")
            and len(columns) == int(info["column_count"])
        ):
            return columns[index]
        return ArrayAccessNode(composite, str(index))
    element = constructed_element(composite, info, index)
    if element is not None:
        return element
    if info["kind"] == "vector" and int(info["component_count"]) <= len(_LANES):
        return MemberAccessNode(composite, _LANES[index])
    return ArrayAccessNode(composite, str(index))


def composite_insert(composite, inserted, indices, type_id, types, lookups):
    """``composite`` with ``inserted`` at ``indices``, or ``None`` where that is not a constructor.

    ``lookups`` holds ``type_name(type id)``, ``length(length id)`` and ``member_name(type id, index)``.
    """
    if not indices:
        return inserted
    info = types.get(type_id, {})
    parts = _parts(info, lookups["length"])
    index = int(str(indices[0]), 0)
    if parts is None or not 0 <= index < len(parts):
        return None

    def member_name(member):
        return lookups["member_name"](type_id, member)

    values = [
        _part(composite, info, position, member_name) for position in range(len(parts))
    ]
    values[index] = composite_insert(
        values[index], inserted, indices[1:], parts[index], types, lookups
    )
    if values[index] is None:
        return None
    if info["kind"] == "array":
        return InitializerListNode(values)
    return FunctionCallNode(lookups["type_name"](type_id) or type_id, values)
