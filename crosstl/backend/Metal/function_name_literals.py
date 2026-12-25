"""``__func__``, the name of the enclosing function.

``__func__`` is a character array with the name of the function whose body it is in ([dcl.fct.def.general]/8). Header
macros pass it on: ``report(messages, __FILE__, __LINE__, __func__)``. ``expand_function_names`` writes it, and the
``__FUNCTION__`` spelling of the same value, as the string literal it equals. The name is the one in the source, also in
an instantiation or a kernel with another ``host_name``, so this runs before templates are instantiated.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["expand_function_names"]

_NAME_RE = re.compile(r"\b(?:__func__|__FUNCTION__)\b")
_NOT_A_FUNCTION = frozenset({"if", "for", "while", "switch", "catch", "return"})


def expand_function_names(preprocessor: Any, code: str) -> str:
    """``code`` with each ``__func__`` in a function body written as the function's name."""

    if _NAME_RE.search(code) is None:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    uses = [match.span() for match in _NAME_RE.finditer(masked)]
    replacements = []
    enclosing: list[str | None] = []
    header_start = position = 0
    for start, end in uses:
        for index in range(position, start):
            character = masked[index]
            if character == "{":
                name = next((name for name in enclosing if name), None)
                enclosing.append(
                    name or _function_name(preprocessor, masked[header_start:index])
                )
            elif character == "}" and enclosing:
                enclosing.pop()
            if character in "{};":
                header_start = index + 1
        position = start
        name = next((name for name in enclosing if name), None)
        if name is not None:
            replacements.append((start, end, f'"{name}"'))
    return preprocessor._apply_text_replacements(code, replacements)


def _function_name(preprocessor: Any, header: str) -> str | None:
    if "(" not in header:
        return None
    if re.search(r"\boperator\s*\(\s*\)\s*\(", header):
        return "operator()"
    name = preprocessor._function_name_from_header(header)
    if not name or name in _NOT_A_FUNCTION:
        return None
    return name.rpartition("::")[2]
