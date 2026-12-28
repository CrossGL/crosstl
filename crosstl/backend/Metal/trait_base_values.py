"""The ``value`` that a type trait inherits from ``metal::true_type`` and its kin.

::

    template <typename T> struct is_wide : metal::false_type {};
    template <> struct is_wide<float> : metal::true_type {};
    ... is_wide<T>::value ? 1.0f : 0.0f

The bases hold no data and one constant ([meta.help]). CrossGL structures have no bases, so
:func:`declare_inherited_values` writes the constant into the trait::

    template <> struct is_wide<float> : metal::true_type { static constexpr constant bool value = true; };

A trait whose body declares a ``value`` keeps it, and so does one whose base is not the library's or such a trait.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["declare_inherited_values"]

_IDENT = r"[A-Za-z_]\w*"
_HEAD = re.compile(
    rf"\b(?:struct|class)\s+(?P<name>{_IDENT})\s*(?P<arguments><[^;{{}}]*>)?\s*(?:final\s*)?"
    r":(?!:)(?P<base>[^;{}]*)\{"
)
_LIBRARY_BASE = re.compile(
    r"(?P<library>(?:::)?metal\s*::\s*)?"
    r"(?:(?P<constant>true|false)_type|(?P<template>bool_constant|integral_constant)\s*<(?P<arguments>.*)>)",
    re.DOTALL,
)
_LIBRARY_NAMES = ("true_type", "false_type", "bool_constant", "integral_constant")
_ACCESS = re.compile(r"\s*(?:public\s+)?(?:struct\s+)?")
_VALUE = re.compile(r"\bvalue\b")


def declare_inherited_values(code: str) -> str:
    """``code`` with the inherited ``value`` of each type trait as its own static member."""
    if not any(name in code for name in _LIBRARY_NAMES):
        return code
    masked = mask_comments_and_literals(code)
    declared = {
        name
        for name in _LIBRARY_NAMES
        if re.search(rf"\b(?:struct|class|using)\s+{name}\b", masked)
    }
    values: dict[str, tuple[str, str]] = {}
    insertions = []
    for head in _HEAD.finditer(masked):
        base = _ACCESS.sub("", head["base"], count=1).strip()
        value = _library_value(base, declared) or values.get(base)
        if value is None or _VALUE.search(masked, head.end(), _end(masked, head.end())):
            continue
        if not head["arguments"] and not masked[: head.start()].rstrip().endswith(">"):
            values[head["name"]] = value
        insertions.append((head.end(), value))
    for position, (value_type, expression) in reversed(insertions):
        member = f" static constexpr constant {value_type} value = {expression}; "
        code = code[:position] + member + code[position:]
    return code


def _library_value(base, declared):
    """The type and the expression of the ``value`` that ``base`` declares when it is one of the library's types."""
    match = _LIBRARY_BASE.fullmatch(base)
    if match is None:
        return None
    if (
        not match["library"]
        and (match["template"] or f"{match['constant']}_type") in declared
    ):
        return None
    if match["constant"]:
        return "bool", match["constant"]
    arguments = match["arguments"].strip()
    if match["template"] == "bool_constant":
        return "bool", f"({arguments})"
    value_type, comma, expression = arguments.partition(",")
    return (value_type.strip(), f"({expression.strip()})") if comma else None


def _end(masked, start):
    """The end of the brace group that begins in front of ``start``."""
    depth = 1
    for match in re.compile(r"[{}]").finditer(masked, start):
        depth += 1 if match.group() == "{" else -1
        if not depth:
            return match.start()
    return len(masked)
