"""The CrossGL value of ``OpConstantNull`` and ``OpUndef``.

``OpConstantNull`` is zero in every member and lane of its type, and ``OpUndef`` is any value the reader likes, a new one
at each use (SPIR-V 1.6, sections 3.52.7 and 3.52.1), so both become the zero value of the type.
"""

from __future__ import annotations

from ..common_ast import InitializerListNode
from .VulkanAst import FunctionCallNode

__all__ = ["zero_value"]

_ZEROS = {"bool": "false", "float": "0.0", "half": "0.0", "double": "0.0"}
_MATRIX_ZERO = "0.0"
# A longer array is no constant that a program writes by hand; its zero stays a call.
_MOST_ELEMENTS = 4096


def _length(type_info, constants):
    length = type_info["length_id"]
    if length in constants:
        length = constants[length]
    try:
        return int(str(length).rstrip("uU"), 0)
    except ValueError:
        return None


def zero_value(type_id, types, constants, name_of):
    """The zero value of ``type_id``, or ``None`` for a type without one, such as a pointer.

    ``name_of`` gives the CrossGL name of a type.
    """
    info = types.get(type_id, {})
    kind = info.get("kind")
    if kind == "scalar":
        name = info.get("name")
        return None if name == "void" else _ZEROS.get(name, "0")
    if kind in ("vector", "cooperative_vector"):
        lane = zero_value(info["component_type"], types, constants, name_of)
        return FunctionCallNode(name_of(type_id), [lane])
    if kind == "cooperative_matrix":
        lane = zero_value(info["component_type"], types, constants, name_of)
        return FunctionCallNode(f"cooperative_matrix_fill<{info['name']}>", [lane])
    if kind == "matrix":
        return FunctionCallNode(name_of(type_id), [_MATRIX_ZERO])
    if kind == "array":
        count = _length(info, constants)
        element = zero_value(info["element_type"], types, constants, name_of)
        if count is None or element is None or count > _MOST_ELEMENTS:
            return None
        return InitializerListNode([element] * count)
    if kind == "struct":
        members = [
            zero_value(member, types, constants, name_of)
            for member in info.get("member_types", [])
        ]
        if None in members:
            return None
        # Structure types get their names after every constant is read.
        value = FunctionCallNode(name_of(type_id) or type_id, members)
        value.spirv_struct_type_id = type_id
        return value
    return None
