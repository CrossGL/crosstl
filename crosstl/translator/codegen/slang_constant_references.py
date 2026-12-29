"""Slang entry parameters for Metal ``constant T&`` buffer arguments.

A Metal kernel takes a small read-only argument by reference to the constant address space:
``constant float& start [[buffer(0)]]`` or ``constant Params& params [[buffer(1)]]``. CrossGL keeps it as a
``ReferenceType`` with ``address_space='constant'``. The Slang generator printed ``float &start``, which slangc does
not accept as an entry parameter. Every Metal kernel with such an argument was invalid.

Slang's ``ConstantBuffer<T>`` is the same argument. A read of ``start`` or ``params.member`` dereferences it
implicitly, and slangc lowers it to a Metal ``constant T* [[buffer(n)]]`` argument, an HLSL ``cbuffer`` and a SPIR-V
``Uniform`` block. A reference in any other address space has no such form and is refused by the caller.
"""

from __future__ import annotations

import copy
import re

from ..ast import AssignmentNode, FunctionCallNode, IdentifierNode, ReferenceType

__all__ = [
    "slang_constant_arguments",
    "slang_constant_index",
    "slang_constant_reference_operand",
    "slang_constant_value",
    "slang_constant_reference_parameter",
]

# A constant buffer that holds one scalar or vector.
_VALUE_TYPE = r"(?:bool|half|double|(?:u?int|float)(?:(?:8|16|32|64)(?:_t)?)?)[2-4]?"
_VALUE_BUFFER = re.compile(rf"ConstantBuffer\s*<\s*({_VALUE_TYPE})\s*>")


def slang_constant_value_type(codegen, node):
    """The type of the value that ``node``, the name of a constant buffer, stands for, or ``None``."""
    if not isinstance(node, IdentifierNode):
        return None
    if node.name in codegen.slang_constant_references:
        return codegen.slang_constant_references[node.name]
    declared = codegen.expression_result_type(node)
    match = _VALUE_BUFFER.fullmatch(str(declared or "").strip())
    return match and codegen.convert_type(match.group(1))


def _read(codegen, node):
    value_type = slang_constant_value_type(codegen, node)
    if value_type is None:
        return node
    return FunctionCallNode(IdentifierNode(value_type), [node])


def slang_constant_arguments(codegen, node):
    """The call ``node`` of a built-in function with its constant buffer arguments converted to the values they hold.

    ``words.Load(C)`` and ``clamp(C, 1u, 3u)`` of a ``ConstantBuffer<uint> C`` have no overload for slangc, or the
    one for a one-component vector.
    """
    name = getattr(node, "function", None)
    name = getattr(name, "name", name)
    arguments = getattr(node, "arguments", None) or []
    converted = str(codegen.convert_type(str(name)))
    if (
        name in codegen.user_function_names
        or re.fullmatch(_VALUE_TYPE, converted)
        or any(converted == slang_constant_value_type(codegen, a) for a in arguments)
    ):
        return node  # A conversion or a parameter reads the buffer.
    read = [_read(codegen, argument) for argument in arguments]
    if all(new is old for new, old in zip(read, arguments)):
        return node
    call = copy.copy(node)
    call.arguments = call.args = read
    return call


def slang_constant_index(codegen, node):
    """The array access ``node`` with a constant buffer as its index converted to the value it holds."""
    index = _read(codegen, node.index)
    if index is node.index:
        return node
    access = copy.copy(node)
    access.index = access.index_expr = index
    return access


def slang_constant_reference_parameter(codegen, parameter):
    """``(declaration, value_type)`` of a ``constant T&`` entry parameter, or ``None`` for any other parameter."""
    reference = getattr(parameter, "param_type", None) or getattr(
        parameter, "vtype", None
    )
    if not isinstance(reference, ReferenceType):
        return None
    if str(getattr(reference, "address_space", "") or "").lower() != "constant":
        return None
    value_type = codegen.convert_type(
        codegen.convert_type_node_to_string(reference.referenced_type)
    )
    codegen.slang_constant_references[parameter.name] = value_type
    return f"ConstantBuffer<{value_type}> {parameter.name}", value_type


def slang_constant_reference_operand(codegen, node):
    """The compound assignment ``node`` with its constant buffer operand converted to the value it holds.

    slangc takes ``t += C`` for a ``ConstantBuffer<uint> C`` as an operator on one-component vectors, whose first
    argument ``t`` is not. Every other operator dereferences the buffer.
    """
    if not isinstance(node, AssignmentNode) or node.operator == "=":
        return node
    value = getattr(node, "value", None)
    read = _read(codegen, value)
    if read is value:
        return node
    converted = AssignmentNode(node.target, read, node.operator)
    converted.source_location = getattr(node, "source_location", None)
    return converted


def slang_constant_value(codegen, node, expression):
    """``expression``, the text of ``node``, as the operand of a ``switch`` or of ``?:``.

    slangc does not read a constant buffer in a ``switch``, and takes ``n < C ? n : C`` for a one-component vector.
    """
    value_type = slang_constant_value_type(codegen, node)
    return expression if value_type is None else f"{value_type}({expression})"
