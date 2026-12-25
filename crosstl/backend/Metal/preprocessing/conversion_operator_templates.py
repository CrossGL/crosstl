"""Conversion operator templates of Metal structures: one ordinary operator for each scalar type they can give.

``template <typename T> operator T() const { return static_cast<T>(real); }`` converts to whatever type a use asks for:
``T`` is deduced as that type ([temp.deduct.conv]). The structure's members become free functions before types are known,
so the template is written out here once per scalar type the program names, except the types that an ordinary conversion
operator of the structure already gives, which wins ([over.match.best]), and the types its constraints exclude. The
CrossGL writer then selects the operator that returns the type a use asks for, and leaves out those that no use selects
(:func:`..aggregate_scalar_conversions.drop_unused_conversions`).
"""

from __future__ import annotations

import re

from ....translator.structure_conversions import (
    registered_structure_conversion_for_identity,
)
from ..value_traits import enable_if_parts

__all__ = ["expand_conversion_operator_templates"]

# The spellings a program may use for each scalar type, one type each: two operators must not give the same type.
_SCALARS = {
    "bool": "bool",
    "char": "char",
    "int8_t": "char",
    "uchar": "uchar",
    "uint8_t": "uchar",
    "short": "short",
    "int16_t": "short",
    "ushort": "ushort",
    "uint16_t": "ushort",
    "int": "int",
    "int32_t": "int",
    "uint": "uint",
    "uint32_t": "uint",
    "unsigned": "uint",
    "long": "long",
    "int64_t": "long",
    "ulong": "ulong",
    "uint64_t": "ulong",
    "size_t": "ulong",
    "half": "half",
    "float": "float",
    "bfloat": "bfloat",
}
# A vector or matrix type names the type of its components.
_SCALAR = re.compile(rf"\b({'|'.join(_SCALARS)})(?:[234](?:x[234])?)?\b")


def expand_conversion_operator_templates(preprocessor, code, structs):
    """Write the conversion operator templates of ``structs`` out in ``code``."""
    replacements = []
    for struct in structs:
        templates = [
            method
            for method in struct.template_methods
            if method.is_conversion_operator
            and method.name.removeprefix("operator ") in method.template_parameters
        ]
        if (
            not templates
            or registered_structure_conversion_for_identity(struct.name) is not None
        ):
            continue
        given = {
            (_SCALARS.get(method.name.removeprefix("operator ")), _receiver(method))
            for method in struct.methods
            if method.is_conversion_operator
        }
        for method in templates:
            written = _instances(preprocessor, code, struct, method, given)
            if written:
                replacements.append((*method.span, "\n".join(written)))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)


def _receiver(method):
    return method.receiver_address_spaces, method.is_const, method.is_volatile


def _instances(preprocessor, code, struct, method, given):
    """The operators that ``method`` stands for, or an empty list when a constraint cannot be evaluated."""
    text = code[slice(*method.span)]
    opened = text.index("<")
    closed = preprocessor._find_matching_template_param_angle(text, opened)
    if closed is None:
        return []
    name = method.name.removeprefix("operator ")
    constraints = _constraints(preprocessor, text[opened + 1 : closed], name)
    if constraints is None:
        return []
    variables = preprocessor._constraint_variables
    names = variables.at(preprocessor) if variables is not None else (None, None)
    outside = code[: method.span[0]] + code[method.span[1] :]
    named = {match.group(1) for match in _SCALAR.finditer(outside)}
    written = []
    for scalar in dict.fromkeys(
        given_type
        for spelling, given_type in _SCALARS.items()
        if spelling in named or spelling == "bool"
    ):
        if (scalar, _receiver(method)) in given:
            continue
        try:
            enabled = all(
                preprocessor._evaluate_template_constraint(
                    constraint,
                    {name: scalar},
                    position=method.span[0],
                    boolean_templates=names[0],
                    namespace_visibility=names[1],
                    lookup_position=method.span[0],
                )
                for constraint in constraints
            )
        except preprocessor._UnrecognizedConstraint:
            return []
        if enabled:
            preprocessor.deduced_conversions.add((struct.name, f"operator {scalar}"))
            written.append(
                preprocessor._replace_identifiers(
                    text[closed + 1 :].strip(), {name: scalar}
                )
            )
    return written


def _constraints(preprocessor, parameters, name):
    """The conditions of the ``enable_if`` parameters beside ``name``; ``None`` when another parameter stays open."""
    found = []
    for parameter in preprocessor._parse_template_parameter_list(parameters):
        if parameter.name == name:
            continue
        if parameter.is_constraint and parameter.constraint_text:
            found.append(parameter.constraint_text)
            continue
        parts = enable_if_parts(preprocessor, parameter.default or "")
        if parts is None:
            return None
        found.append(parts[0])
    return found
