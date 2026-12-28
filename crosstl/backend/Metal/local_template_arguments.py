"""Template arguments of a call that name constants of the calling body.

::

    constexpr int sub = 8;
    dequantize<U, sub, bits>(wc, scale, bias, w_dq);

The instantiation stands outside the body that declares ``sub``, so the argument has to be the constant's value.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import Any, Sequence

__all__ = ["without_local_constants"]


_NAME_RE = re.compile(r"[A-Za-z_]\w*")
_CONSTANT_RE = re.compile(r"\bconst(?:expr)?\b[^;{}()]*[{(]?")
_VALUE_RE = re.compile(r"([A-Za-z_]\w*)\s*[={]")


def _constant_values(preprocessor: Any, code: str) -> dict[str, list[int]]:
    """Name -> the positions behind ``const ... name =`` and ``const ... name {``, in the order of the text."""
    analysis = preprocessor._source_analysis(code)
    if analysis.constant_values is None:
        analysis.constant_values = _scan_constant_values(code)
    return analysis.constant_values


def _scan_constant_values(code: str) -> dict[str, list[int]]:
    values: dict[str, list[int]] = {}
    for declaration in _CONSTANT_RE.finditer(code):
        for value in _VALUE_RE.finditer(code, *declaration.span()):
            values.setdefault(value[1], []).append(value.end())
    return values


def _last_before(positions: list[int], limit: int) -> int:
    """The last of the sorted ``positions`` up to ``limit``, or -1."""
    index = bisect_right(positions, limit)
    return positions[index - 1] if index else -1


def without_local_constants(
    preprocessor: Any, code: str, position: int, arguments: Sequence[str]
) -> list[str]:
    """``arguments`` of the call at ``position`` with the integral constants of the function around it as values."""

    names = {name for text in arguments for name in _NAME_RE.findall(text)}
    declared = _constant_values(preprocessor, code) if names else {}
    # The last declaration before the call has to be in the function around it.
    nearest = max(
        (_last_before(declared[name], position) for name in names if name in declared),
        default=-1,
    )
    if nearest < 0:
        return list(arguments)
    owners = [
        function.body_span
        for function in preprocessor._find_non_template_function_definitions(
            code, preprocessor._find_template_declaration_spans(code)
        )
        if function.body_span[0] <= position < function.body_span[1]
    ]
    if not owners or nearest < owners[-1][0]:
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
