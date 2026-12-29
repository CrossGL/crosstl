"""Partial ordering of function templates that all accept a call.

::

    template <typename A, typename T> void add(device atomic<A>* data, long offset, T value);
    template <typename T> void add(device atomic<uint>* data, long offset, T value);

Both accept ``add(words, i, short(1))``. The second is more specialized: the parameters of the first deduce from its
parameters and not the other way round, so it is the one called ([temp.func.order]).
"""

from __future__ import annotations

from typing import Any, Sequence

from .argument_conversion_ranks import parameter_text, without_worse_conversions
from .partial_struct_specializations import select_most_specialized
from .template_function_parameters import template_function_pointer_parameter

__all__ = ["most_specialized_methods", "most_specialized_templates"]


def most_specialized_methods(
    preprocessor: Any,
    enabled: Sequence[tuple[Any, dict[str, str]]],
    argument_types: Sequence[Any],
) -> list[tuple[Any, dict[str, str]]]:
    """The template methods of ``enabled`` that a call with ``argument_types`` can mean, one where C++ picks one."""
    return most_specialized_templates(
        preprocessor, without_worse_conversions(preprocessor, enabled, argument_types)
    )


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
                parameter_text(preprocessor, template)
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
