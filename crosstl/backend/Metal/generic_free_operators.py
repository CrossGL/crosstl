"""Free operator templates over any type, such as ``template <typename T> T operator-(const thread T& a)``.

The operator takes every structure, but its body only compiles for those with the members it names. MLX's tiles have
``kNumFrags`` and ``frag_at``, so ``-tile`` calls it, while a complex number has an operator of its own. Instances are
made for the structures of the program that have all these members, and the code generator picks one for each
expression by overload resolution.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["generic_operand_structures"]

_QUALIFIERS = re.compile(r"\b(?:const|thread|threadgroup|device|constant)\b|&")


def _operand_type(parameter_type: str) -> str:
    return _QUALIFIERS.sub(" ", parameter_type).strip()


def _named_members(parameter: str, operands: list[str], text: str) -> set[str]:
    """The members that ``text`` names of the type ``parameter`` and of its objects ``operands``."""
    names = set(re.findall(rf"\b{re.escape(parameter)}\s*::\s*([A-Za-z_]\w*)", text))
    objects = {
        *operands,
        *re.findall(rf"\b{re.escape(parameter)}\s+([A-Za-z_]\w*)", text),
    }
    for name in objects:
        names.update(
            re.findall(rf"(?<![\w.]){re.escape(name)}\s*\.\s*([A-Za-z_]\w*)", text)
        )
    return names


def generic_operand_structures(
    preprocessor: Any, definition: Any, structures: list
) -> list[str]:
    """The names of the ``structures`` that the operator template ``definition`` can take as its only type."""
    if len(definition.template_parameters) != 1:
        return []
    [parameter] = definition.template_parameters
    operands = [
        name
        for name, declared in zip(
            preprocessor._parameter_identifier_names(definition.parameters),
            definition.parameter_types,
        )
        if name and _operand_type(declared) == parameter
    ]
    if not operands:
        return []
    needed = _named_members(
        parameter, operands, preprocessor._mask_comments_and_literals(definition.body)
    )
    if not needed:
        return []
    return [
        structure.name
        for structure in structures
        if needed <= {
            *structure.data_member_names,
            *(member.name for member in structure.data_members),
            *(
                method.name
                for method in (*structure.methods, *structure.template_methods)
            ),
            *structure.type_aliases,
            *structure.type_alias_templates,
        }
    ]
