"""Function templates whose calls have the type of their first argument.

::

    template <typename T> enable_if_t<is_floating_point_v<T>, T> max(T a, T b);
    template <typename T, typename U> enable_if_t<is_integral_v<T> && is_integral_v<U>, T> max(T a, U b);

Whichever of these a call ``max(x, y)`` selects, its first parameter ``T a`` deduces ``T`` from ``x``
([temp.deduct.call]) and it returns ``T``. The call therefore has the type of ``x`` without resolving it.
"""

from __future__ import annotations

import re
from typing import Any

from .text_scanners import trailing_name_start

__all__ = ["declared_return_type", "returns_first_argument_type"]

_ENABLER = re.compile(r"(?:typename\s+)?(?:(?:::\s*)?metal\s*::\s*)?enable_if_t\s*<")
_SPECIFIERS = re.compile(r"\b(?:constexpr|inline|static|METAL_FUNC)\b|\[\[[^\]]*\]\]")


def declared_return_type(preprocessor: Any, template: Any) -> str | None:
    """The return type ``template`` spells, without its specifiers and with a return-type enabler removed."""
    header = template.source[
        : preprocessor._find_next_top_level_char(template.source, 0, "{")
    ]
    start = preprocessor._function_parameter_start(header)
    if start is None:
        return None
    name_start = trailing_name_start(header[:start], template.name)
    if name_start is None:
        return None
    result = _SPECIFIERS.sub(" ", header[:name_start]).strip()
    enabler = _ENABLER.match(result)
    if enabler is None:
        return result
    end = preprocessor._find_matching_template_param_angle(result, enabler.end() - 1)
    if end != len(result) - 1:
        return None
    arguments = preprocessor._split_template_parameter_list(result[enabler.end() : end])
    return arguments[1].strip() if len(arguments) == 2 else None


def returns_first_argument_type(preprocessor: Any, template: Any) -> bool:
    """Whether ``template`` is ``T name(T first, ...)`` for a type parameter ``T`` of its own."""
    result = declared_return_type(preprocessor, template)
    if (
        result not in template.template_parameters
        or result in template.variadic_template_parameters
    ):
        return False
    parameters = preprocessor._split_top_level_commas(
        preprocessor._template_function_parameter_text(template) or ""
    )
    return (
        re.fullmatch(
            rf"(?:const\s+)?{re.escape(result)}(?:\s+const)?(?:\s+[A-Za-z_]\w*)?",
            parameters[0].strip(),
        )
        is not None
    )
