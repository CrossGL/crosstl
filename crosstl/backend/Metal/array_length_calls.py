"""Calls of ``constexpr`` functions that take an array for its length alone.

``template <typename T, int N> constexpr int count(const constant T (&table)[N]) { return N; }`` never reads
``table``, so ``constexpr constant int n = count(weights);`` is a number however ``weights`` is defined, and
``float sums[n]`` needs that number. The other passes evaluate calls whose arguments are numbers, and a call that says
its template arguments; :func:`with_array_lengths` writes the ones that such an array gives.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .array_reference_parameters import array_arguments, deduced_extents
from .struct_instance_parameters import template_parameter_list

__all__ = ["array_length_functions", "with_array_lengths"]

_REFERENCE = re.compile(r"\(\s*&")
_ELEMENT = re.compile(r"^(?P<qualified>.+?)\s*\(\s*&", re.DOTALL)
_QUALIFIER = re.compile(r"\b(?:const|thread|device|constant|threadgroup)\b")


def _takes_a_length(preprocessor, function):
    header = function.source[: function.source.find("{")]
    if _REFERENCE.search(header) is None:
        return False
    parameters = preprocessor._static_constexpr_function_parameters(function)
    return any(kind is None for _name, kind, _default in parameters or ())


def array_length_functions(preprocessor, functions):
    """The names of ``functions``, lists by name, of which one takes an array and does not read it."""
    return {
        name
        for name, candidates in functions.items()
        if any(_takes_a_length(preprocessor, function) for function in candidates)
    }


def with_array_lengths(preprocessor, code, call, functions):
    """``call`` with all template arguments of the function, or as it is if its arrays do not give them."""
    candidates = functions[call.name]
    if len(candidates) != 1 or not candidates[0].is_template:
        return call
    function = candidates[0]
    given = list(call.template_arguments or [])
    names = list(function.template_parameters)
    if len(given) >= len(names):
        return call
    header = function.source[: function.source.find("{")]
    parameters = [
        text.strip()
        for text in preprocessor._split_top_level_commas(
            template_parameter_list(preprocessor, header, function.name) or ""
        )
    ]
    arrays = array_arguments(preprocessor, code, call, ({}, {}, {}, {}))
    bindings = deduced_extents(parameters, arrays, set(names))
    if bindings is None:
        return call
    for parameter, array in zip(parameters, arrays):
        element = _ELEMENT.match(parameter)
        if element is not None and array is not None and array.element:
            name = _QUALIFIER.sub(" ", element["qualified"]).strip()
            if name in names:
                bindings.setdefault(name, _QUALIFIER.sub(" ", array.element).strip())
    arguments = given + [
        bindings.get(name) or function.template_parameter_defaults.get(name)
        for name in names[len(given) :]
    ]
    if None in arguments:
        return call
    return replace(call, template_arguments=arguments)
