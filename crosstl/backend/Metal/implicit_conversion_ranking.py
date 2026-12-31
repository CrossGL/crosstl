"""The member function that a call selects when an argument has to be converted.

::

    struct Mix {
        float at(float x) const;
        float3 at(float3 x) const;
        Pair at(Pair p) const;
    };

    mix.at(count)  // count is a ``ushort``

An overload that takes every argument as it is needs no ranking. Otherwise each argument has a conversion to the type of
its parameter: none, a promotion or another one ([over.ics.rank]/4). A number converts to every other type of number, and
to each vector as all its components (MSL 4, section 2.2), a vector to nothing, and a structure to nothing. The overload
is selected that converts no argument worse than each other one does, and at least one better ([over.match.best]/2).

``converted_overload`` answers ``None`` where the arguments don't tell, or where a rule it doesn't know may apply: a type
that isn't known, pointers and arrays, and structures with constructors, conversion operators or base classes.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple, Sequence

from .overload_precedence import _builtin_value_type

__all__ = ["MethodCallTypes", "converted_overload"]

_PROMOTED = {"bool", "char", "uchar", "short", "ushort"}
_SAME, _PROMOTION, _CONVERSION, _NONE = range(4)


class MethodCallTypes(NamedTuple):
    """The arguments of a member call beside the parameters of one overload, and the types of both."""

    parameter_types: list[str]
    argument_types: list[str | None]
    parameters: list[str]
    arguments: list[str]


class _Unknown(Exception):
    """The conversion of an argument that no rule here covers."""


def converted_overload(
    preprocessor: Any,
    candidates: Sequence[tuple[Any, Sequence[str], Sequence[str]]],
    argument_types: Sequence[str | None],
    structs_by_name: Mapping[str, Any],
) -> Any | None:
    """The best of the ``(method, parameter types, parameter texts)`` in ``candidates``, or ``None``."""

    if None in argument_types:
        return None
    viable = []
    try:
        for method, types, texts in candidates:
            ranks = [
                _rank(preprocessor, declared, text, given, structs_by_name)
                for declared, text, given in zip(types, texts, argument_types)
            ]
            if _NONE not in ranks:
                viable.append((method, ranks))
    except _Unknown:
        return None
    best = [
        method
        for method, ranks in viable
        if all(
            other is method
            or ranks != others
            and all(rank <= against for rank, against in zip(ranks, others))
            for other, others in viable
        )
    ]
    return best[0] if len(best) == 1 else None


def _rank(
    preprocessor: Any,
    declared: str,
    text: str,
    given: str,
    structs_by_name: Mapping[str, Any],
) -> int:
    if any(mark in value for mark in "*[(" for value in (declared, text, given)):
        raise _Unknown
    declared, given = (value.rstrip("& ") for value in (declared, given))
    if declared == given:
        return _SAME
    parameter = _builtin_value_type(preprocessor, declared)
    argument = _builtin_value_type(preprocessor, given)
    for builtin, name in ((parameter, declared), (argument, given)):
        if builtin is None and not _converts_to_nothing(structs_by_name.get(name)):
            raise _Unknown
    if parameter is None or argument is None:
        return _NONE
    if parameter == argument:
        return _SAME
    if "bfloat" in parameter + argument:
        raise _Unknown
    if argument[-1].isdigit() or "&" in text and "const" not in text.split():
        # A reference that can change its argument needs one of its own type.
        return _NONE
    return _PROMOTION if parameter == "int" and argument in _PROMOTED else _CONVERSION


def _converts_to_nothing(struct: Any | None) -> bool:
    """Whether the known structure has only itself as a type, and nothing but itself converts to it."""

    return struct is not None and not (
        struct.constructors
        or struct.base_clause
        or any(
            method.is_conversion_operator
            for method in (*struct.methods, *struct.template_methods)
        )
    )
