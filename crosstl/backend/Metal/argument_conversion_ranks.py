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

from .builtin_type_spellings import canonical_vector_types
from .function_specialization import _metal_declared_type_and_name
from .preprocessing.support import _MetalStructMethod
from .scalar_type_identity import canonical_scalar_type_spelling

__all__ = ["parameter_text", "without_worse_conversions"]

_QUALIFIERS = re.compile(r"\b(?:device|constant|threadgroup|thread|const|volatile)\b")
# The types a conversion of another argument type can make: a class argument of a template takes its class as it is.
_NUMBERS = re.compile(
    r"(?:bool|u?char|u?short|u?int|u?long|size_t|ptrdiff_t|half|b?float|u?int(?:8|16|32|64)_t|unsigned\b.*)[234]?"
)


def _value_type(spelling: str) -> str:
    text = " ".join(_QUALIFIERS.sub(" ", spelling).replace("&", " ").split())
    return canonical_scalar_type_spelling(canonical_vector_types(text)) or text


def parameter_text(preprocessor: Any, template: Any) -> str:
    """The parameters of a template function or template method, as the source writes them."""
    if isinstance(template, _MetalStructMethod):
        return template.parameters
    return preprocessor._template_function_parameter_text(template) or ""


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
            parameter_text(preprocessor, template)
        )
        matches = set()
        for position, (parameter, argument) in enumerate(zip(parameters, given)):
            if not _NUMBERS.fullmatch(argument):
                continue
            declared = _metal_declared_type_and_name(parameter)
            if declared is None:
                continue
            spelled = declared[0]
            for name, bound in bindings.items():
                spelled = re.sub(rf"\b{re.escape(name)}\b", str(bound), spelled)
            if _value_type(spelled) == argument:
                matches.add(position)
        exact.append(matches)
    return [
        candidate
        for candidate, matches in zip(enabled, exact)
        if not any(matches < other for other in exact)
    ]
