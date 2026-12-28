"""The enumerations that a Metal unit declares, found in its text."""

from __future__ import annotations

import re
from typing import NamedTuple

from ...translator.codegen.array_utils import evaluate_literal_int_expression
from .member_enums import _literal_value
from .text_scanners import mask_comments_and_literals

__all__ = [
    "ENUM",
    "EnumDeclaration",
    "arithmetic_base",
    "enumerator_types",
    "enumerators",
    "namespace_enums",
]

_IDENT = r"[A-Za-z_]\w*"
ENUM = re.compile(
    rf"\benum\b\s*(?P<scoped>(?:class|struct)\b\s*)?(?P<name>{_IDENT})?\s*(?P<type>:(?!:)[^;{{}}]+)?\{{"
)


class EnumDeclaration(NamedTuple):
    name: str | None
    scoped: bool
    enumerators: list[str]
    namespace: str  # "" for the global one
    span: tuple[int, int]


def enumerators(masked: str, start: int, code: str | None = None):
    """``[(name, value or None)]`` of the enumerators behind the brace at ``start``, or ``None`` for other text.

    ``masked`` is ``code`` without comments and literals.
    """
    found, begin, depth = [], start + 1, 0
    for match in re.compile(r"[](){}[,]").finditer(masked, start + 1):
        character = match.group()
        if character in "([{":
            depth += 1
        elif depth and character in ")]}":
            depth -= 1
        elif depth == 0 and character in ",}":
            text = (code or masked)[begin : match.start()].strip()
            begin = match.end()
            member = re.fullmatch(rf"({_IDENT})\s*(?:=(.+))?", text, re.DOTALL)
            if member is not None:
                found.append((member[1], member[2] and member[2].strip()))
            elif text or character == ",":
                return None
            if character == "}":
                return found
        elif depth == 0:
            return None
    return None


def arithmetic_base(masked: str, match: re.Match) -> str | None:
    """The declared base, or the promoted integer type when every value is known."""
    if match["scoped"]:
        return None
    if match["type"]:
        return match["type"][1:].strip()
    members = enumerators(masked, match.end() - 1)
    if members is None:
        return None
    number, low, high = -1, 0, 0
    known = {}
    for name, expression in members:
        if expression is None:
            number += 1
        else:
            number = _literal_value(expression)
            if number is None:
                number = evaluate_literal_int_expression(expression, known)
            if number is None:
                return None
        known[name] = number
        low, high = min(low, number), max(high, number)
    if -(1 << 31) <= low and high < 1 << 31:
        return "int"
    if low >= 0 and high < 1 << 32:
        return "uint"
    return None


def enumerator_types(code: str) -> dict[str, str]:
    """The enumeration of each enumerator of ``code``, by its name and by ``Enumeration::name``.

    A name that several enumerations declare is left out.
    """
    found: dict[str, str] = {}
    repeated = set()
    if "enum" not in code:
        return found
    masked = mask_comments_and_literals(code)
    for match in ENUM.finditer(masked):
        name = match["name"]
        for member, _value in enumerators(masked, match.end() - 1) or ():
            if not match["scoped"] and (
                found.setdefault(member, name or "int") != (name or "int")
            ):
                repeated.add(member)
            if name:
                found[f"{name}::{member}"] = name
    return {name: enum for name, enum in found.items() if name not in repeated}


def namespace_enums(masked: str, scopes) -> list[EnumDeclaration]:
    """The enumerations at namespace scope, where ``scopes`` knows the namespaces of ``masked``."""
    found = []
    for match in ENUM.finditer(masked):
        frame = scopes.innermost(match.start())
        members = enumerators(masked, match.end() - 1)
        if frame is not None and frame.namespace is None or members is None:
            continue
        found.append(
            EnumDeclaration(
                match["name"],
                bool(match["scoped"]),
                [name for name, _value in members],
                scopes.namespace_at(match.start()),
                match.span(),
            )
        )
    return found
