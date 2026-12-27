"""Local pointers into Metal buffers of packed vectors.

A buffer marked ``@buffer_layout(hlsl_structured)``, or a helper's pointer to one, holds ``vec3`` elements 12 bytes
apart, so its Metal declaration is ``device packed_float3*``. A local pointer made from it, ``device vec3* q = b +
2``, names only the CrossGL type. Declared ``device float3*``, it would step 16 bytes, and MSL has no conversion
between the two pointer types (MSL 3.2 section 2.2.3).

:func:`plan_packed_pointer_locals` follows the initializers and assignments of each function's local pointers to the
buffers they come from and returns the storage type of those that point to packed vectors. A pointer that takes both
a packed and an unpacked source is refused, because Metal has no type for it.
"""

from __future__ import annotations

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    IdentifierNode,
    PointerType,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from ..refusals import MetalRefusal
from .ast_walk import walk_ast_values

__all__ = ["plan_packed_pointer_locals"]

_PACKED = "packed_"


def _sources(node):
    """The names of the pointers whose memory a pointer value may address, ``None`` for any other source."""
    if isinstance(node, IdentifierNode):
        return {node.name}
    if isinstance(node, BinaryOpNode) and node.operator in ("+", "-"):
        # An offset names no pointer; an integer variable is dropped later, as no buffer or pointer has its name.
        names = _sources(node.left)
        if node.operator == "+":
            names = (names | _sources(node.right)) - {None}
        return names or {None}
    if isinstance(node, TernaryOpNode):
        return _sources(node.true_expr) | _sources(node.false_expr)
    if isinstance(node, UnaryOpNode) and node.operator == "&":
        operand = node.operand
        if isinstance(operand, ArrayAccessNode):
            return _sources(operand.array_expr)
        if isinstance(operand, UnaryOpNode) and operand.operator == "*":
            return _sources(operand.operand)
    return {None}


def _is_pointer_parameter(parameter):
    vtype = parameter.param_type
    return isinstance(vtype, PointerType) or "StructuredBuffer" in str(
        getattr(vtype, "name", "")
    )


def _function_locals(function, storages, map_type):
    pointers = {}
    values = {}
    for node in walk_ast_values(function.body):
        if isinstance(node, VariableNode) and isinstance(node.var_type, PointerType):
            pointers.setdefault(node.name, []).append(node)
            if node.initial_value is not None:
                values.setdefault(node.name, []).append(node.initial_value)
        elif (
            isinstance(node, AssignmentNode)
            and node.operator == "="
            and isinstance(node.target, IdentifierNode)
        ):
            values.setdefault(node.target.name, []).append(node.value)
    pointees = {
        name: {map_type(node.var_type.pointee_type) for node in nodes}
        for name, nodes in pointers.items()
    }
    known = {
        name: storage for name, storage in storages.items() if name not in pointers
    }
    memory = {
        parameter.name
        for parameter in function.parameters or []
        if _is_pointer_parameter(parameter)
    } | set(pointers)
    sources = {
        name: set().union(*(_sources(value) for value in values.get(name, ())))
        for name in pointers
    }
    changed = True
    while changed:
        changed = False
        for name in pointers:
            packed = {known[source] for source in sources[name] if source in known}
            packed = {
                storage
                for storage in packed
                if pointees[name] == {storage[len(_PACKED) :]}
            }
            if packed and name not in known:
                known[name] = packed.pop()
                changed = True
    for name, nodes in pointers.items():
        if name not in known:
            continue
        if any(
            source not in known and (source is None or source in memory)
            for source in sources[name]
        ):
            raise MetalRefusal(
                f"Metal pointer '{name}' in '{function.name}' addresses both {known[name]} elements and elements "
                "with another stride, which one pointer type cannot"
            )
        for node in nodes:
            yield id(node), known[name]


def plan_packed_pointer_locals(
    functions, buffer_storages, parameter_storages, map_type
):
    """The packed storage type of each local pointer into a buffer of packed vectors, by the declaration's ``id``."""
    shared = {
        name: storage[0]
        for name, storage in buffer_storages.items()
        if storage[0].startswith(_PACKED)
    }
    planned = {}
    for function in functions:
        storages = dict(shared)
        for parameter in getattr(function, "parameters", None) or []:
            storages.pop(parameter.name, None)
            storage = parameter_storages.get(
                id(parameter), buffer_storages.get(parameter.name)
            )
            if storage is not None and storage[0].startswith(_PACKED):
                storages[parameter.name] = storage[0]
        if storages and getattr(function, "body", None) is not None:
            planned.update(_function_locals(function, storages, map_type))
    return planned
