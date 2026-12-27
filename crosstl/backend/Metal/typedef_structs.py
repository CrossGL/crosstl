"""Structures that only a typedef names, ``typedef struct { uint n; } Args;``, for the types of expressions.

The typedef name is the structure's name ([dcl.typedef]/9), so ``args`` in ``void f(Args args)`` has the type ``Args``
and ``args.n`` the type ``uint``. Passes that rewrite structures read only ``struct Name { ... };`` definitions, whose
spans they edit. :func:`typedef_struct_definitions` reads the others in the same form for lookups that change no text.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .trait_operand_types import typedef_aggregate_bodies

__all__ = ["typedef_struct_definitions"]


def typedef_struct_definitions(preprocessor: Any, code: str) -> list[Any]:
    """The definitions of the plain structures in ``code`` that a typedef names, without those that have functions."""
    if "typedef" not in code:
        return []
    ignored = preprocessor._find_comment_and_literal_spans(code)
    found = {}
    for kind, (start, end), name in typedef_aggregate_bodies(
        code,
        lambda text, opening: preprocessor._find_matching_delimiter(
            text, opening, "{", "}"
        ),
        lambda position: preprocessor._containing_span(position, ignored) is not None,
    ):
        if kind != "struct" or name in found:
            continue
        for definition in preprocessor._find_concrete_struct_definitions(
            f"struct {name} {{{code[start:end]}}};"
        ):
            if definition.name == name and not (
                definition.methods or definition.template_methods
            ):
                found[name] = replace(
                    definition, span=(start - 1, end + 1), body_span=(start, end)
                )
    return list(found.values())
