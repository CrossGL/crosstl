"""The type of a call to the only declaration of a function template.

::

    template <typename T, size_t N> vec<T, N> to_vec(constant array<T, N>& a);

    const auto strides = to_vec(params.strides);  // array<long, 4> strides;

``strides`` has the declared return type with the arguments the call deduces substituted ([temp.deduct]/5):
``vec<long, 4>``. The rules for return types that name no parameter, or that are one parameter, cannot type it.

Only a name with one declaration is typed, so no overload resolution is needed. A parameter that is neither spelled
nor deduced, and a result other than a built-in scalar or vector or a known structure, leave the call untyped.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping

from .call_template_deduction import (
    TemplateDeductionConflict,
    deduce_omitted_template_arguments,
)
from .first_argument_results import declared_return_type

__all__ = ["deduced_call_result", "known_value_type", "returns_dependent_value"]

_PARAMETER_NAME_RE = re.compile(r"(?<=[\s*&>])[A-Za-z_]\w*\s*$")
_ARRAY_PARAMETER_RE = re.compile(r"(?<=[\s>])[A-Za-z_]\w*\s*(?:\[[^\[\]]*\]\s*)+$")


def returns_dependent_value(preprocessor: Any, template: Any) -> bool:
    """Whether ``template`` returns a value whose type names its template parameters."""

    result = declared_return_type(preprocessor, template)
    return (
        bool(result)
        and not template.template_constraints
        and not template.variadic_template_parameters
        and not re.search(r"[*&]|\b(?:auto|decltype)\b", result)
        and bool(
            set(re.findall(r"[A-Za-z_]\w*", result)) & set(template.template_parameters)
        )
    )


def deduced_call_result(
    preprocessor: Any,
    template: Any,
    expr: str,
    structs_by_name: Mapping[str, Any] | None,
    infer_operand: Callable[[str], str | None],
    expand_aliases: Callable[[str], str],
) -> str | None:
    """The type of ``expr``, one whole call to ``template``.

    ``expand_aliases`` writes alias templates in a type as the types they name, so that ``result_t<half>`` is known.
    """

    open_paren = preprocessor._find_next_top_level_char(expr, 0, "(")
    if open_paren is None:
        return None
    spelled: list[str] = []
    angle = expr.find("<", 0, open_paren)
    if angle >= 0:
        angle_end = preprocessor._find_matching_template_param_angle(expr, angle)
        if angle_end is None:
            return None
        spelled = preprocessor._split_top_level_commas(expr[angle + 1 : angle_end])
    names = list(template.template_parameters)
    if len(spelled) > len(names):
        return None
    bindings = {name: value.strip() for name, value in zip(names, spelled)}
    text = preprocessor._template_function_parameter_text(template) or ""
    parameters = [
        # `threadgroup T rows[N]` declares a pointer.
        _PARAMETER_NAME_RE.sub("", _ARRAY_PARAMETER_RE.sub("*", part.rstrip()))
        for part in preprocessor._split_top_level_commas(text)
    ]
    arguments = preprocessor._split_top_level_commas(expr[open_paren + 1 : -1])
    if len(bindings) < len(names):
        types = [infer_operand(argument.strip()) for argument in arguments]
        try:
            bindings.update(
                deduce_omitted_template_arguments(
                    [("typename", name) for name in names],
                    len(spelled),
                    [
                        _without_namespaces(
                            preprocessor._replace_identifiers(parameter, bindings)
                        )
                        for parameter in parameters
                    ],
                    [_without_namespaces(found) for found in types],
                )
            )
        except TemplateDeductionConflict:
            return None
    result = declared_return_type(preprocessor, template)
    if result is None or any(
        name not in bindings
        for name in names
        if re.search(rf"\b{re.escape(name)}\b", result)
    ):
        return None
    concrete = preprocessor._normalize_inferred_expression_type(
        expand_aliases(preprocessor._replace_identifiers(result, bindings))
    )
    return known_value_type(preprocessor, concrete, structs_by_name)


def known_value_type(preprocessor, name: str | None, structs_by_name) -> str | None:
    """``name`` when it is a scalar or vector type, else the structure that it names, also through an alias."""
    if not name or preprocessor._is_metal_scalar_or_vector_type(name):
        return name or None
    return preprocessor._inferred_aggregate_type(name, structs_by_name)


def _without_namespaces(type_text: str | None) -> str | None:
    # The argument's type and the parameter may qualify one template differently: `metal::array`, `array`.
    if type_text is None:
        return None
    return re.sub(r"(?<![\w>])(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)+", "", type_text)
