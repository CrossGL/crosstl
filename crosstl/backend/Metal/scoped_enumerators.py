"""Enumerators of scoped enums as constant expressions.

::

    enum class Mode { rows, cols };

    template <int N, Mode M> bool tile(...) { if constexpr (M == Mode::rows) { ... } }
    tile<64, Mode::rows>(...);

``Mode::rows`` is a converted constant expression a template parameter of type ``Mode`` accepts ([temp.arg.nontype]).
``scoped_enumerator_values`` gives each enumerator's value ([dcl.enum]/2) under ``Mode::rows`` and, for an enum of a
namespace, ``ns::Mode::rows``. An enumerator whose value does not fold, those that follow it, and the enumerators of
enums that share a name are left out, so that a use of them stays refused.
"""

from __future__ import annotations

from typing import Any

from ...translator.codegen.array_utils import evaluate_literal_int_expression

__all__ = ["scoped_enumerator_values"]


def scoped_enumerator_values(enums: Any, constants: dict[str, int]) -> dict[str, int]:
    """``{"Mode::rows": 0}`` for the scoped enums of ``enums``; ``constants`` are the program's integral constants."""

    declared = [
        enum for enum in enums or () if getattr(enum, "is_scoped", False) and enum.name
    ]
    names = [enum.name for enum in declared]
    values: dict[str, int] = {}
    for enum in declared:
        if names.count(enum.name) != 1:
            continue
        qualified = getattr(enum, "qualified_name", None) or enum.name
        known = dict(constants)
        following: int | None = 0
        for member, initializer in enum.members:
            value = (
                following
                if initializer is None
                else evaluate_literal_int_expression(initializer, known)
            )
            if value is None:
                break
            known[member] = value
            for owner in dict.fromkeys((enum.name, qualified)):
                values[f"{owner}::{member}"] = known[f"{owner}::{member}"] = int(value)
            following = int(value) + 1
    return values
