"""Colour outputs of 8-bit integers in Metal fragment functions.

A ``[[color(n)]]`` output is a scalar or vector of ``float``, ``half``, ``int``, ``uint``, ``short`` or ``ushort`` (MSL
4.1 section 5.2.3.5). CrossGL can declare ``u8vec4`` there. Such an output is declared with 16-bit components, which
hold every value of it; the attachment's format decides what is kept either way.
"""

from __future__ import annotations

from copy import deepcopy

from ..ast import PrimitiveType, VectorType
from ..semantics.builtin_input_reads import stage_entries
from ..semantics.hub_types import iter_structs, type_from_node

__all__ = ["widen_metal_color_outputs"]

_BYTES = frozenset({(8, "i"), (8, "u")})


def widen_metal_color_outputs(program):
    """``program`` with 16-bit types for the 8-bit integer outputs of its fragment entries; a copy if it has any."""
    if not any(True for _ in _byte_outputs(program)):
        return program
    program = deepcopy(program)
    for node, slot, value_type in list(_byte_outputs(program)):
        component = PrimitiveType("uint16" if value_type.kind == "u" else "int16")
        lanes = value_type.lanes
        setattr(node, slot, component if lanes == 1 else VectorType(component, lanes))
    return program


def _byte_outputs(program):
    """``(node, attribute that holds the type, type)`` of every such output."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    for kind, function, _helpers, _stage in stage_entries(program):
        if kind != "fragment" or function is None:
            continue
        slots = [(function, "return_type")]
        for parameter in function.parameters or []:
            if {str(name) for name in parameter.qualifiers or []} & {"out", "inout"}:
                slots.append((parameter, "param_type"))
        for node, slot in slots:
            struct = structs.get(getattr(getattr(node, slot, None), "name", None))
            values = [(node, slot)]
            if struct is not None:
                values = [(member, "member_type") for member in struct.members or []]
            for holder, name in values:
                value_type = type_from_node(getattr(holder, name, None))
                if (
                    value_type is not None
                    and (value_type.bits, value_type.kind) in _BYTES
                ):
                    yield holder, name, value_type
