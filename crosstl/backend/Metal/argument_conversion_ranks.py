"""Overloads of function templates that take an argument as it is, beside others that convert it.

::

    template <typename S> S offset(uint elem, constant S* strides);
    template <typename S> S offset(uint3 elem, constant S* strides);

``offset(tid.z, strides)`` can call both, since a scalar converts to a vector. An argument that has the type of its
parameter outranks one that is converted ([over.ics.rank]/3), so it calls the first.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .function_specialization import _metal_declared_type_and_name
from .scalar_type_identity import canonical_scalar_type_spelling

__all__ = ["without_worse_conversions"]

_QUALIFIERS = re.compile(r"\b(?:device|constant|threadgroup|thread|const|volatile)\b")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def _value_type(spelling: str) -> str:
    text = " ".join(_QUALIFIERS.sub(" ", spelling).replace("&", " ").split())
    return canonical_scalar_type_spelling(text) or text


def without_worse_conversions(
    preprocessor: Any,
    enabled: Sequence[tuple[Any, Any]],
    argument_types: Sequence[Any],
) -> list[tuple[Any, Any]]:
    """The candidates that no other one outranks through an argument it takes unconverted."""

    if len(enabled) < 2 or None in argument_types:
        return list(enabled)
    given = [_value_type(argument) for argument in argument_types]
    exact = []
    for template, bindings in enabled:
        parameters = preprocessor._split_top_level_commas(
            preprocessor._template_function_parameter_text(template) or ""
        )
        matches = set()
        for position, (parameter, argument) in enumerate(zip(parameters, given)):
            declared = _metal_declared_type_and_name(parameter)
            if declared is None:
                continue
            spelled = _IDENTIFIER.sub(
                lambda name: str(bindings.get(name.group(0), name.group(0))),
                declared[0],
            )
            if _value_type(spelled) == argument:
                matches.add(position)
        exact.append(matches)
    return [
        candidate
        for candidate, matches in zip(enabled, exact)
        if not any(matches < other for other in exact)
    ]
