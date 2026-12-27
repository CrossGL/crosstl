"""The copies of helper functions that a translated artifact holds, in project reports.

A target can need an operand as a constant where a helper takes it as a parameter. The translator copies the helper
for each constant (:mod:`crosstl.translator.semantics.immediate_parameters`), and the artifact's
``helperSpecializations`` lists each copy: the function it was made from, its name, the constants it holds, and the
functions that call it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from crosstl.translator.semantics.immediate_parameters import HELPER_SPECIALIZATIONS

__all__ = [
    "FIELD",
    "helper_specialization_reasons",
    "recorded_helper_specializations",
]

FIELD = "helperSpecializations"
_FIELDS = frozenset(("function", "name", "arguments", "callers"))


def recorded_helper_specializations(ast) -> list[dict[str, Any]]:
    """The records that the lowering of the CrossGL program ``ast`` left."""
    return list(ast.annotations.get(HELPER_SPECIALIZATIONS, ()))


def helper_specialization_reasons(index: int, artifact: Mapping[str, Any]) -> list[str]:
    """What is wrong with the records of the report's artifact ``index``."""
    if FIELD not in artifact:
        return []
    prefix = f"artifacts[{index}].{FIELD}"
    records = artifact[FIELD]
    if not isinstance(records, list) or not records:
        return [f"{prefix} must be a non-empty array"]
    reasons = []
    for position, record in enumerate(records):
        where = f"{prefix}[{position}]"
        if not isinstance(record, Mapping) or set(record) != _FIELDS:
            reasons.append(f"{where} must have the fields {', '.join(sorted(_FIELDS))}")
            continue
        for field in ("function", "name"):
            if not _is_name(record[field]):
                reasons.append(f"{where}.{field} must be a non-empty string")
        callers = record["callers"]
        if not isinstance(callers, list) or not all(map(_is_name, callers)):
            reasons.append(f"{where}.callers must be an array of names")
        arguments = record["arguments"]
        if not isinstance(arguments, list) or not all(map(_is_argument, arguments)):
            reasons.append(
                f"{where}.arguments must be an array of parameters with integer values"
            )
    names = [
        record["name"]
        for record in records
        if isinstance(record, Mapping) and _is_name(record.get("name"))
    ]
    if len(set(names)) != len(names):
        reasons.append(f"{prefix} must name each copy once")
    return reasons


def _is_name(value):
    return isinstance(value, str) and bool(value)


def _is_argument(value):
    return (
        isinstance(value, Mapping)
        and set(value) == {"parameter", "value"}
        and _is_name(value["parameter"])
        and isinstance(value["value"], list)
        and bool(value["value"])
        and all(
            isinstance(lane, int) and not isinstance(lane, bool)
            for lane in value["value"]
        )
    )
