"""Result types of the atomic functions of Metal's library, for call arguments and ``auto`` locals.

``const auto slot = atomic_fetch_add_explicit(&messages->count, 1, memory_order_relaxed);`` gives ``slot`` the value type of
the atomic object (MSL 6.15.4): ``uint`` when ``count`` is an ``atomic_uint`` or an ``atomic<unsigned int>``. The exchange
functions that report success return ``bool``.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .builtin_type_spellings import canonical_builtin_type

__all__ = ["atomic_call_result_type"]

_CALL_RE = re.compile(
    r"(?:(?:::\s*)?metal\s*::\s*)?atomic_"
    r"(?P<operation>(?:fetch_(?:add|sub|min|max|and|or|xor)|load|exchange|compare_exchange_weak)(?:_explicit)?)\s*\("
)
_OBJECT_RE = re.compile(
    r"(?:(?:::)?metal::)?(?:atomic<(?P<value>\w+(?: \w+)?)>|atomic_(?P<name>int|uint|bool|float|ulong))"
)
_MEMBER_RE = re.compile(r"&\s*(?P<access>[A-Za-z_]\w*\s*(?:\.|->)\s*[A-Za-z_]\w*)")
_QUALIFIER_RE = re.compile(
    r"\b(?:const|volatile|device|constant|threadgroup|thread|coherent(?:\(\w+\))?)\b"
)


def atomic_call_result_type(
    preprocessor: Any,
    expression: str,
    struct_field_types: dict[str, dict[str, str]] | None,
    infer: Callable[[str], str | None],
) -> str | None:
    """The type of ``expression`` when it is one call of such a function on an object of known type."""

    match = _CALL_RE.match(expression)
    if match is None:
        return None
    opening = match.end() - 1
    close = preprocessor._find_matching_delimiter(expression, opening, "(", ")")
    if close != len(expression) - 1:
        return None
    if match.group("operation").startswith("compare_exchange"):
        return "bool"
    arguments = preprocessor._split_top_level_commas(expression[opening + 1 : close])
    pointer = arguments[0].strip()
    member = _MEMBER_RE.fullmatch(pointer)
    declared = (
        preprocessor._struct_member_field_type(
            member.group("access"), struct_field_types
        )
        if member is not None
        else (infer(pointer) or "").rstrip("*")
    )
    text = preprocessor._normalize_template_argument_text(
        _QUALIFIER_RE.sub(" ", declared or "")
    )
    found = _OBJECT_RE.fullmatch(text)
    if found is None:
        return None
    return found.group("name") or canonical_builtin_type(found.group("value"))
