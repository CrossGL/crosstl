"""``typename T::value_type`` in CUDA and HIP sources: the type ``T::value_type``.

``typename`` tells a C++ compiler that a name which depends on a template parameter is a type ([temp.res]p2). It changes
no meaning, and an expression or a declaration may start with it, so :func:`drop_dependent_typename` takes it away
before parsing. The ``typename`` that declares a template parameter stays.
"""

from __future__ import annotations

import re

__all__ = ["drop_dependent_typename"]

_WORD = re.compile(r"[A-Za-z_]\w*")


def drop_dependent_typename(tokens, value):
    """``tokens`` without each ``typename`` before a qualified name; ``value(token)`` is the text of a token."""
    kept = []
    significant = [index for index, token in enumerate(tokens) if value(token).strip()]
    values = [value(tokens[index]) for index in significant]
    dropped = {
        index
        for at, index in enumerate(significant)
        if values[at] == "typename" and _names_a_member(values, at + 1)
    }
    if not dropped:
        return tokens
    for index, token in enumerate(tokens):
        if index not in dropped:
            kept.append(token)
    return kept


def _names_a_member(values, at):
    """Whether a name at ``at``, with its template arguments, is followed by ``::``."""
    if values[at : at + 1] == ["::"]:
        at += 1
    if at >= len(values) or not _WORD.fullmatch(values[at]):
        return False
    at += 1
    if values[at : at + 1] == ["<"]:
        depth = nested = 0
        while at < len(values):
            text = values[at]
            if text in ("(", "["):
                nested += 1
            elif text in (")", "]"):
                nested -= 1
            elif text in ("{", "}", ";"):
                return False
            elif not nested:
                depth += (text == "<") - (len(text) if set(text) == {">"} else 0)
            at += 1
            if depth <= 0:
                break
    return values[at : at + 1] == ["::"]
