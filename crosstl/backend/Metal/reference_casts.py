"""Casts to a reference written as casts to a pointer.

``reinterpret_cast<thread uint&>(x)`` is ``*reinterpret_cast<thread uint*>(&x)`` ([expr.reinterpret.cast]/11), and so
is ``(thread uint&)x`` for a type that ``x`` does not have. The pointer casts know how each target reads one type's
bytes as another, so the reference casts take their form. Two of them have their own meaning elsewhere and stay: the
elements of a SIMD-group matrix (``m.thread_elements()``), and an array taken as a shorter one
(array_prefix_arguments.py).
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["reference_casts_as_pointer_casts"]

_REINTERPRETING = re.compile(r"\breinterpret_cast\s*<")
_QUALIFIED = r"(?:(?:const|volatile)\s+)*(?:thread|device|constant|threadgroup)\b"
_C_STYLE = re.compile(rf"\(\s*(?P<type>{_QUALIFIED}[^()&*;{{}}=]*?)\s*&\s*\)\s*")
_ARRAY = re.compile(r"(?:\b|::)array\s*<")
_NAME = re.compile(r"(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
_MEMBER = re.compile(r"\s*(?:\.|->)\s*[A-Za-z_]\w*")
_CLOSERS = {"(": ")", "[": "]"}


def _matching(preprocessor: Any, code: str, start: int) -> int | None:
    end = preprocessor._find_matching_delimiter(
        code, start, code[start], _CLOSERS[code[start]]
    )
    return None if end is None else end + 1


def _postfix_end(preprocessor: Any, code: str, start: int) -> int | None:
    """The end of the postfix expression at ``start``, the operand of a C-style cast."""
    if code[start : start + 1] == "(":
        end = _matching(preprocessor, code, start)
    else:
        name = _NAME.match(code, start)
        end = None if name is None else name.end()
    while end is not None:
        member = _MEMBER.match(code, end)
        if member is not None:
            end = member.end()
        elif code[end : end + 1] in ("(", "["):
            end = _matching(preprocessor, code, end)
        else:
            break
    return end


def _as_pointer_cast(target: str, operand: str) -> str | None:
    if _ARRAY.search(target) or "thread_elements" in operand:
        return None
    return f"(*reinterpret_cast<{target.strip()}*>(&({operand.strip()})))"


def _reinterpreting(preprocessor: Any, code: str, match: re.Match):
    angle = match.end() - 1
    angle_end = preprocessor._find_matching_angle(code, angle)
    if angle_end is None:
        return None
    target = code[angle + 1 : angle_end].rstrip()
    if not target.endswith("&") or target.endswith("&&"):
        return None
    paren = angle_end + 1
    while code[paren : paren + 1].isspace():
        paren += 1
    if code[paren : paren + 1] != "(":
        return None
    end = _matching(preprocessor, code, paren)
    if end is None:
        return None
    return end, _as_pointer_cast(target[:-1], code[paren + 1 : end - 1])


def _c_style(preprocessor: Any, code: str, match: re.Match):
    before = code[: match.start()].rstrip()
    if re.search(r"[\w\])>]$", before) and not re.search(
        r"\b(?:return|else|do|case)$", before
    ):
        # `f(thread uint&)` declares a parameter without a name.
        return None
    end = _postfix_end(preprocessor, code, match.end())
    if end is None:
        return None
    return end, _as_pointer_cast(match.group("type"), code[match.end() : end])


def reference_casts_as_pointer_casts(preprocessor: Any, code: str) -> str:
    """``code`` with each reinterpreting cast to a reference as the pointer cast that it means."""
    for pattern, read in ((_REINTERPRETING, _reinterpreting), (_C_STYLE, _c_style)):
        if pattern.search(code) is None:
            continue
        ignored = preprocessor._find_comment_and_literal_spans(code)
        position = 0
        while True:
            match = pattern.search(code, position)
            if match is None:
                break
            position = match.end()
            if preprocessor._containing_span(match.start(), ignored) is not None:
                continue
            cast = read(preprocessor, code, match)
            if cast is None or cast[1] is None:
                continue
            end, text = cast
            # The operand can hold another cast, which the search meets next.
            code = code[: match.start()] + text + code[end:]
            ignored = preprocessor._find_comment_and_literal_spans(code)
    return code
