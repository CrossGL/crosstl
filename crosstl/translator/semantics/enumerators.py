"""The enumerations of a program and the names of their constants."""

from __future__ import annotations

from .. import ast as A

__all__ = ["enumerations", "enumerator_names", "is_scalar_enumeration"]


def enumerations(program) -> list:
    """The enumerations that ``program`` declares."""
    return [
        node
        for node in getattr(program, "structs", None) or []
        if isinstance(node, A.EnumNode)
    ]


def is_scalar_enumeration(enum):
    """Whether ``enum`` has no payload variants, so each of its values is an integer."""
    return not any(
        getattr(variant, "fields", None) or getattr(variant, "data", None)
        for variant in getattr(enum, "variants", None) or []
    )


def enumerator_names(program) -> frozenset:
    """``E::A`` for every enumerator of an enum without payloads; each is a constant expression (C++17 10.2)."""
    return frozenset(
        f"{enum.name}::{variant.name}"
        for enum in enumerations(program)
        if enum.name and is_scalar_enumeration(enum)
        for variant in getattr(enum, "variants", None) or []
        if getattr(variant, "name", None)
    )
