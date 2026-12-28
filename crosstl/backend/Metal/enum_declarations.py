"""The enumerations that a Metal unit declares, found in its text."""

from __future__ import annotations

import re
from typing import NamedTuple

from .text_scanners import mask_comments_and_literals

__all__ = [
    "ENUM",
    "EnumDeclaration",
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
