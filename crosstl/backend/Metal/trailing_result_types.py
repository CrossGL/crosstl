"""Functions that name their result type behind their parameters, ``auto twice(T v) -> T { return v + v; }``.

The type is the same as in front of the name ([dcl.fct]/2). Passes that make an instance of a function template read
the type in front, and left the parameter's name in a trailing one: ``auto twice_float(float v) -> T``.
:func:`leading_result_types` writes the type in front. One that names a parameter, as ``decltype(v + w)`` can, stays
(see :mod:`.dependent_result_templates`), and so does the type of a function that is defined outside of its class,
whose names are looked up in the class.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["leading_result_types"]

_AUTO_FUNCTION = re.compile(r"\bauto(?=\s+(?:operator\b|[A-Za-z_]\w*\s*\())")
_ARROW = re.compile(
    r"\s*(?:(?:const|volatile|thread|device|constant|threadgroup|noexcept)\b\s*)*(?P<arrow>->)(?P<type>[^;{}()\[\]]*)(?=[;{])"
)


def leading_result_types(code: str) -> str:
    """``code`` with each trailing result type written in front of the function's name."""
    if "->" not in code or "auto" not in code:
        return code
    masked = mask_comments_and_literals(code)
    parts, position = [], 0
    for auto in _AUTO_FUNCTION.finditer(masked):
        opening = masked.find("(", auto.end())
        if masked[auto.end() : opening].split() == ["operator"]:
            opening = masked.find("(", masked.find(")", opening))  # ``operator()(``
        closing = _closing(masked, opening)
        arrow = _ARROW.match(masked, closing + 1) if closing > 0 else None
        if arrow is None or auto.start() < position:
            continue
        declared = code[arrow.start("type") : arrow.end("type")]
        parts += [
            code[position : auto.start()],
            declared.strip(),
            code[auto.end() : arrow.start("arrow")].rstrip(),
            " " + "\n" * declared.count("\n"),
        ]
        position = arrow.end()
    return "".join(parts) + code[position:] if parts else code


def _closing(masked, opening):
    depth = 0
    for i in range(opening, len(masked)) if opening >= 0 else ():
        depth += {"(": 1, ")": -1}.get(masked[i], 0)
        if depth == 0:
            return i
    return -1
