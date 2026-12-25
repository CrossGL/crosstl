"""Template arguments of a call that name constants of the calling body.

::

    constexpr int sub = 8;
    dequantize<U, sub, bits>(wc, scale, bias, w_dq);

The instantiation stands outside the body that declares ``sub``, so the argument has to be the constant's value.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .name_patterns import any_name

__all__ = ["without_local_constants"]


def without_local_constants(
    preprocessor: Any, code: str, position: int, arguments: Sequence[str]
) -> list[str]:
    """``arguments`` of the call at ``position`` with the integral constants of the function around it as values."""

    names = {name for text in arguments for name in re.findall(r"[A-Za-z_]\w*", text)}
    if not names:
        return list(arguments)
    declared = re.compile(
        r"\b(?:const|constexpr)\b[^;{}()]*?\b(?:"
        + any_name(sorted(names))
        + r")\s*(?:=|\{)"
    )
    if declared.search(code, 0, position) is None:
        return list(arguments)
    owners = [
        function.body_span
        for function in preprocessor._find_non_template_function_definitions(
            code, preprocessor._find_template_declaration_spans(code)
        )
        if function.body_span[0] <= position < function.body_span[1]
    ]
    if not owners or declared.search(code, owners[-1][0], position) is None:
        return list(arguments)
    aliases = preprocessor._collect_local_type_alias_bindings(code, owners)
    constants = {
        name: binding.value
        for name, binding in preprocessor._local_integral_constant_bindings_at(
            preprocessor._collect_local_integral_constant_bindings(
                code,
                owners,
                aliases,
                preprocessor._materialization_constexpr_function_index(code),
            ),
            position,
        ).items()
        if binding.value is not None and name in names
    }
    if not constants:
        return list(arguments)
    return [
        preprocessor._substitute_template_argument_static_constants(argument, constants)
        for argument in arguments
    ]
