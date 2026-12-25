"""The body of a Metal constructor whose member initializers use braces.

The first brace after ``Box(float a, float b) : x{a, b}, y{b, a} {}`` opens the initializer of ``x``, not the body
([class.base.init] in the C++ standard, which the Metal Shading Language is based on).
"""

from __future__ import annotations

import re

__all__ = ["constructor_body_start"]

_MEMBER_NAME_END = re.compile(r"[A-Za-z_]\w*\s*\Z")
_DELIMITERS = {"{": "}", "(": ")"}


def constructor_body_start(preprocessor, text, start, brace):
    """The position of the brace that opens the function body, given the first ``brace`` after ``start``.

    It is ``brace`` itself unless a constructor's member initializer list comes before the body.
    """
    parameters = preprocessor._function_parameter_start(text[start:brace])
    if parameters is None:
        return brace
    end = preprocessor._find_matching_delimiter(text, start + parameters, "(", ")")
    if end is None:
        return brace
    colon = preprocessor._find_next_top_level_char(text[:brace], end + 1, ":")
    if colon is None:
        return brace
    position = colon + 1
    while position < len(text):
        # An initializer: a member name and its parenthesized or braced arguments.
        opening = min(
            (
                found
                for found in (text.find("(", position), text.find("{", position))
                if found >= 0
            ),
            default=None,
        )
        if opening is None or not _MEMBER_NAME_END.search(text[position:opening]):
            return brace
        closing = preprocessor._find_matching_delimiter(
            text, opening, text[opening], _DELIMITERS[text[opening]]
        )
        if closing is None:
            return brace
        rest = re.compile(r"\s*([,{])").match(text, closing + 1)
        if rest is None:
            return brace
        if rest.group(1) == "{":
            return rest.end() - 1
        position = rest.end()
    return brace
