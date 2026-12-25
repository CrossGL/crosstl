"""Partial ordering of function templates that all accept a call.

::

    template <typename A, typename T> void add(device atomic<A>* data, long offset, T value);
    template <typename T> void add(device atomic<uint>* data, long offset, T value);

Both accept ``add(words, i, short(1))``. The second is more specialized: the parameters of the first deduce from its
parameters and not the other way round, so it is the one called ([temp.func.order]).
"""

from __future__ import annotations

from typing import Any, Sequence

from .partial_struct_specializations import select_most_specialized
from .template_function_parameters import template_function_pointer_parameter

__all__ = ["most_specialized_templates"]


def most_specialized_templates(
    preprocessor: Any, enabled: Sequence[tuple[Any, dict[str, str]]]
) -> list[tuple[Any, dict[str, str]]]:
    """The template of ``enabled`` that is more specialized than every other, or all of them when none is.

    Only unconstrained templates with as many parameters each are ordered: a constraint does not make a template more
    specialized, and one with default arguments is compared by the parameters the call gives, which are not known here.
    """

    patterns = []
    for template, _bindings in enabled:
        parameters = [
            parameter
            for parameter in preprocessor._split_top_level_commas(
                preprocessor._template_function_parameter_text(template) or ""
            )
            if parameter.strip()
        ]
        if template.template_constraints or any("=" in text for text in parameters):
            return list(enabled)
        types = []
        for parameter in parameters:
            pointer = template_function_pointer_parameter(parameter)
            if pointer is not None:
                types.append(preprocessor._normalize_template_argument_text(pointer[1]))
                continue
            subscriptable = preprocessor._pointer_or_array_parameter_type(parameter)
            types.append(
                preprocessor._normalize_template_argument_text(
                    subscriptable.pointer_type
                    if subscriptable is not None
                    else preprocessor._function_parameter_value_type(parameter)
                )
            )
        patterns.append((types, list(template.template_parameters)))
    if len({len(types) for types, _names in patterns}) != 1:
        return list(enabled)
    best = select_most_specialized(patterns)
    return list(enabled) if best is None else [enabled[best]]
