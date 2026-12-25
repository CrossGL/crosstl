"""The type of a functional cast in a call argument: ``float(x)``, ``metal::float2(x, y)``, ``lib::wide_t<half>(x)``."""

from __future__ import annotations

import re
from typing import Any

from .builtin_type_spellings import canonical_builtin_type

__all__ = ["functional_cast_type"]

_CAST_RE = re.compile(
    r"(?P<type>(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*(?P<next>[(<])"
)


def functional_cast_type(preprocessor: Any, expression: str) -> str | None:
    """The built-in type that ``expression`` converts to, or None when it is not one such cast.

    An alias template (``opmath_t<T>``) reaches an instantiated body with concrete arguments and names a built-in type there.
    """

    match = _CAST_RE.match(expression)
    if match is None:
        return None
    opening, name = match.start("next"), match.group("type")
    if match.group("next") == "<":
        close = preprocessor._find_matching_angle(expression, opening)
        if close is None:
            return None
        name = expression[: close + 1]
        opening = len(expression) - len(expression[close + 1 :].lstrip())
        if expression[opening : opening + 1] != "(":
            return None
    if (
        preprocessor._find_matching_delimiter(expression, opening, "(", ")")
        != len(expression) - 1
    ):
        return None
    if name in preprocessor._METAL_SCALAR_VECTOR_TYPES:
        return preprocessor._normalize_inferred_type(name)
    if not re.search(r"[:<]", name):
        return None
    if preprocessor._instantiated_aliases is not None:
        name = preprocessor._instantiated_aliases.expand(name)
    name = canonical_builtin_type(
        re.sub(r"^\s*(?:::\s*)?metal\s*::\s*", "", name.strip())
    )
    if name in preprocessor._METAL_SCALAR_VECTOR_TYPES:
        return preprocessor._normalize_inferred_type(name)
    return None
