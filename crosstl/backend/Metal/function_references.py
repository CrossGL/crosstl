"""Function parameters declared as references to functions.

``float (&op)(float, float)`` takes the same arguments as ``float (*op)(float, float)`` and is called the same way: a
reference to a function and a pointer to it both name one function at each call ([dcl.ref], [conv.func]).
``function_references_as_pointers`` writes the reference as the pointer, which ``function_arguments.py`` resolves. The
text ``Scale (&factors)(x)`` in an expression calls a temporary object instead, so only the parameter lists of function
definitions and prototypes are read.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["function_references_as_pointers"]

_REFERENCE_RE = re.compile(
    r"(?<=[\w>*&\s])\(\s*(?P<reference>&)\s*[A-Za-z_]\w*\s*\)\s*\("
)
_STATEMENT_KEYWORDS = frozenset({"if", "for", "while", "switch", "return"})


def function_references_as_pointers(preprocessor: Any, code: str) -> str:
    """``code`` with each function reference parameter declared as a function pointer."""

    if _REFERENCE_RE.search(code) is None:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    replacements = []
    for match in _REFERENCE_RE.finditer(masked):
        opening = _enclosing_parenthesis(masked, match.start())
        if opening is not None and _declares_function(preprocessor, masked, opening):
            replacements.append((*match.span("reference"), "*"))
    return preprocessor._apply_text_replacements(code, replacements)


def _enclosing_parenthesis(masked: str, position: int) -> int | None:
    depth = 0
    for index in range(position - 1, -1, -1):
        character = masked[index]
        if character in "{};":
            return None
        if character == ")":
            depth += 1
        elif character == "(":
            if depth == 0:
                return index
            depth -= 1
    return None


def _declares_function(preprocessor: Any, masked: str, opening: int) -> bool:
    # `type name(` before the parameter list and a body or `;` after it.
    head = re.search(
        r"[\w>*&\]]\s*[\s*&]\s*([A-Za-z_]\w*)\s*$",
        masked[max(opening - 400, 0) : opening],
    )
    if head is None or head.group(1) in _STATEMENT_KEYWORDS:
        return False
    if re.search(
        r"\breturn\s+[A-Za-z_]\w*\s*$", masked[max(opening - 400, 0) : opening]
    ):
        return False
    closing = preprocessor._find_matching_delimiter(masked, opening, "(", ")")
    if closing is None:
        return False
    return (
        re.match(r"\s*(?:const\s*)?[{;]", masked[closing + 1 : closing + 200])
        is not None
    )
