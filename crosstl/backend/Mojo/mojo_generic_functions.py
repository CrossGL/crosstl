"""Mojo functions over any SIMD type as CrossGL generic functions.

A Mojo function takes a value of any SIMD type through its compile-time parameters, or through the unbound type
``SIMD``, and ``type_of(x)`` names the type of its parameter ``x``::

    def combine[dtype: DType, width: SIMDLength](x: SIMD[dtype, width], y: SIMD[dtype, width]) -> SIMD[dtype, width]:
    def twice(x: SIMD) -> type_of(x):

Both are CrossGL's ``generic<T> T combine(T x, T y)``, whose ``T`` each call binds to its argument's type. Parameters
written with the same type text share one ``T``; every parameter of the unbound type ``SIMD`` has its own.
"""

from __future__ import annotations

import re

__all__ = ["generic_types", "parameters_of_result_type"]

_PARAMETERIZED = re.compile(r"^(?:SIMD|Scalar)\[(?P<parameters>[\w\s,]+)\]$")
_PARAMETER_NAME = re.compile(r"(?:^\[|,)\s*([A-Za-z_]\w*)\s*:")


def generic_types(function, taken) -> dict[str, str]:
    """The CrossGL type parameter of each generic Mojo type ``function`` names, in declaration order.

    The keys are type texts, and ``type_of(x)`` for each generic parameter ``x``. ``taken`` holds the names a type
    parameter cannot have.
    """
    declared = getattr(function, "generic_parameters", None)
    own = set(_PARAMETER_NAME.findall(declared)) if isinstance(declared, str) else set()
    types, names = {}, []
    for parameter in getattr(function, "params", None) or []:
        text = parameter.vtype.strip() if isinstance(parameter.vtype, str) else ""
        match = _PARAMETERIZED.match(text)
        shared = match is not None and own.intersection(
            name.strip() for name in match.group("parameters").split(",")
        )
        if not shared and text != "SIMD":
            continue
        if not shared or text not in types:
            names.append(_fresh_name({*taken, *names}))
        if shared:
            types.setdefault(text, names[-1])
        types[f"type_of({parameter.name})"] = types[text] if shared else names[-1]
    return types


def parameters_of_result_type(function, taken) -> set[int]:
    """The indices of the parameters whose generic type is also what ``function`` returns."""
    result = getattr(function, "return_type", None)
    types = generic_types(function, taken)
    name = types.get(result.strip()) if isinstance(result, str) else None
    if name is None:
        return set()
    return {
        index
        for index, parameter in enumerate(getattr(function, "params", None) or [])
        if types.get(f"type_of({parameter.name})") == name
    }


def _fresh_name(taken):
    index, name = 0, "T"
    while name in taken:
        index += 1
        name = f"T{index}"
    return name
