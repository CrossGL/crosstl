"""Whether a template argument is a type where its parameter wants a type, and a value where it wants a value.

``scale<uchar>(x)`` cannot mean ``template <uint bits, typename T> float scale(T)``, and ``scale<5>(x)`` cannot mean
``template <typename T> float scale(T)``: deduction fails for an argument of the other kind ([temp.arg]/3,
[temp.deduct]/2). Overloads of one name are told apart by that.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["argument_kind_fits", "explicit_arguments_fit"]

_VALUE = re.compile(
    r"[(+\-!~\s]*(?:\d[\w.]*|\.\d[\w.]*|true|false|(?:sizeof|alignof)(?=\s*\())\b.*",
    re.DOTALL,
)


def argument_kind_fits(
    preprocessor: Any, declaration: Any, parameter: str, argument: str
) -> bool:
    """Whether ``argument`` can be ``parameter`` of ``declaration``; an argument of unknown kind can."""
    text = argument.strip()
    if parameter in (getattr(declaration, "template_parameter_types", None) or {}):
        name = text.rpartition("::")[2].strip()
        return name not in preprocessor._METAL_SCALAR_VECTOR_TYPES
    return _VALUE.fullmatch(text) is None


def explicit_arguments_fit(
    preprocessor: Any, declaration: Any, arguments: Sequence[str]
) -> bool:
    """Whether ``declaration`` can take ``arguments``, those that a call writes, as its first template arguments."""
    names = declaration.template_parameters
    packs = getattr(declaration, "variadic_template_parameters", None) or ()
    for name, argument in zip(names, arguments):
        if name in packs:
            return True
        if not argument_kind_fits(preprocessor, declaration, name, argument):
            return False
    return len(arguments) <= len(names) or any(name in packs for name in names)
