"""Arguments of Metal parameters that the generator declares as address-space references.

A helper-function parameter in a named address space is emitted as a reference, such as ``constant T& value``
(MSL 4.1 §4: a variable in the device or constant address space is passed by pointer or reference). A reference
binds the argument object itself, and no temporary can be created in the device or constant address space, so the
argument cannot be wrapped in a value conversion: ``f(bfloat(value))`` for a ``constant bfloat&`` parameter has no
viable overload. An argument whose type already is the parameter's type is passed unchanged.
"""

from __future__ import annotations

from ..ast import (
    ArrayType,
    PointerType,
    ReferenceType,
)

__all__ = [
    "BUFFER_ADDRESS_SPACES",
    "binds_address_space_reference",
    "has_parameter_value_type",
]

BUFFER_ADDRESS_SPACES = frozenset({"constant", "device"})


def binds_address_space_reference(generator, func_name, index):
    """Whether parameter ``index`` of the only overload of ``func_name`` is emitted as an address-space reference."""

    parameters = _parameters(generator, func_name)
    if parameters is None or index >= len(parameters):
        return False
    parameter = parameters[index]
    raw_type = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
    if isinstance(raw_type, ReferenceType):
        return True
    if isinstance(raw_type, (PointerType, ArrayType)) or generator.is_array_type_node(
        raw_type
    ):
        return False
    return generator.parameter_address_space(parameter) is not None


def has_parameter_value_type(generator, argument, parameter_type):
    """Whether ``argument`` has the Metal value type of ``parameter_type``, ignoring references and ``const``."""

    argument_type = generator.expression_result_type(argument)
    if argument_type is None or parameter_type is None:
        return False
    if isinstance(argument_type, ReferenceType):
        argument_type = argument_type.referenced_type
    expected = _value_type(
        generator.map_type(generator.type_name_string(parameter_type))
    )
    actual = _value_type(generator.map_type(argument_type))
    return bool(expected) and expected == actual


def _value_type(mapped):
    text = str(mapped or "").strip()
    while text.endswith("&"):
        text = text[:-1].rstrip()
    if text.startswith("const "):
        text = text[len("const ") :].lstrip()
    return text


def _parameters(generator, func_name):
    overloads = generator.function_overloads_by_name.get(func_name, [])
    if len(overloads) != 1:
        return None
    return list(
        getattr(overloads[0], "parameters", getattr(overloads[0], "params", [])) or []
    )
