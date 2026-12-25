"""Calls that mean a Metal library function because the program's overloads take its own structures.

::

    template <typename T> Pair<T> simd_shuffle_and_fill_up(Pair<T> data, Pair<T> filling, ushort delta);
    kernel void k(...) { out[i] = simd_shuffle_and_fill_up(in[i], 0.0f, 1); }

Deduction of ``Pair<T>`` from a number fails ([temp.deduct.call]), so such a call means the library's function, or an
overload of the program that is no template. No template arguments are missing then.
"""

from __future__ import annotations

import re
from typing import Collection, Sequence

from .call_result_types import is_library_name

__all__ = ["chooses_library_overload"]

_NUMBER = re.compile(
    r"(?:metal::)?(?:packed_)?"
    r"(?:bool|char|uchar|short|ushort|int|uint|long|ulong|half|float|bfloat|u?int(?:8|16|32|64)_t|size_t)"
    r"(?:[234](?:x[234])?)?"
)
_QUALIFIERS = re.compile(
    r"\b(?:const|constexpr|volatile|device|constant|threadgroup|thread)\b|[&\s]|^::"
)
_INSTANCE = re.compile(r"(?:\w+::)*(\w+)<.*>")


def chooses_library_overload(
    name: str,
    argument_types: Sequence[str | None],
    parameter_types: Sequence[Sequence[str]],
    structures: Collection[str],
) -> bool:
    """Whether each overload, given by its ``parameter_types``, takes one of ``structures`` where a number is passed."""
    if not is_library_name(name) or not parameter_types:
        return False
    numbers = [
        argument is not None
        and _NUMBER.fullmatch(_QUALIFIERS.sub("", argument)) is not None
        for argument in argument_types
    ]
    return all(
        any(
            is_number and _names_structure(parameter, structures)
            for is_number, parameter in zip(numbers, parameters)
        )
        for parameters in parameter_types
    )


def _names_structure(parameter: str, structures: Collection[str]) -> bool:
    instance = _INSTANCE.fullmatch(_QUALIFIERS.sub("", parameter))
    return instance is not None and instance.group(1) in structures
