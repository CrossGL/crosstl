"""Argument-count checks for Metal member functions.

``_MetalStructMethod.parameter_names`` lists only *named* parameters, so it is
not an arity: an unnamed tag parameter such as ``metal::bool_constant<B>`` is
part of the signature but has no name. Overload selection that compares
argument counts has to count every declared parameter and honour defaults.
"""

from __future__ import annotations

import re
from typing import Callable, List, Tuple

SplitCommas = Callable[[str], List[str]]
SplitAssignment = Callable[[str], Tuple[str, object]]


def parameter_arity(
    parameters: str,
    split_commas: SplitCommas,
    split_assignment: SplitAssignment,
) -> tuple[int, int]:
    """Return ``(required, total)`` for a parameter-list text.

    ``void`` and an empty list take no arguments. A parameter with a default
    value, and every parameter after it, is optional.
    """
    items = [item.strip() for item in split_commas(parameters) if item.strip()]
    if items == ["void"]:
        items = []
    required = len(items)
    for index, item in enumerate(items):
        _declaration, default = split_assignment(item)
        if default is not None and str(default).strip():
            required = index
            break
    return required, len(items)


def accepts_argument_count(
    parameters: str,
    count: int,
    split_commas: SplitCommas,
    split_assignment: SplitAssignment,
) -> bool:
    """Whether a call with ``count`` arguments can bind to ``parameters``."""
    if "..." in parameters:
        required, _total = parameter_arity(
            parameters.replace("...", ""), split_commas, split_assignment
        )
        return count >= max(0, required - 1)
    required, total = parameter_arity(parameters, split_commas, split_assignment)
    return required <= count <= total


_NAMED_PARAMETER_RE = re.compile(
    r"(?P<type>.*[\s*&>])(?P<name>[A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*", re.DOTALL
)
_TYPE_WORDS = frozenset(
    "const volatile device constant thread threadgroup coherent unsigned signed struct typename".split()
)
_INTEGER_WORDS = frozenset({"int", "short", "long", "char"})


_COMMENT_OR_ATTRIBUTE_RE = re.compile(r"\[\[.*?\]\]|/\*.*?\*/|//[^\n]*", re.DOTALL)


def is_unnamed_parameter(parameter: str) -> bool:
    """Whether ``parameter`` declares a type only, as in ``T low(T)`` or ``uint32_t /*index*/``."""
    declaration = _COMMENT_OR_ATTRIBUTE_RE.sub(" ", parameter).strip()
    match = _NAMED_PARAMETER_RE.fullmatch(declaration)
    words = match.group("type").split() if match is not None else []
    return (
        match is None
        or set(words) <= _TYPE_WORDS
        and (
            match.group("name") in _INTEGER_WORDS
            or not {"unsigned", "signed"} & set(words)
        )
    ) and re.fullmatch(r"[\w\s:<>,*&]+", declaration) is not None


def with_every_parameter_named(parameters: list[str]) -> list[str]:
    """The declarations of ``parameters``, with a name for each that has none.

    A function that hands its parameters on needs a name for the ``uint32_t`` of ``operator()(T value, uint32_t)``.
    """
    return [
        (
            f"{_COMMENT_OR_ATTRIBUTE_RE.sub(' ', parameter).strip()} unnamed_{index}"
            if is_unnamed_parameter(parameter)
            else parameter
        )
        for index, parameter in enumerate(parameters)
    ]


_DROPPABLE_ARGUMENT_RE = re.compile(
    r"(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*"
    r"(?:\s*<[^;{}()]*>)?\s*(?:\{\s*\}|\(\s*\))?"
)


def named_parameter_arguments(
    parameters: str,
    arguments: list[str],
    split_commas: SplitCommas,
    declared_name: Callable[[str], object],
) -> list[str] | None:
    """The call ``arguments`` bound to *named* parameters, in order.

    An argument for an unnamed parameter (a tag such as
    ``metal::bool_constant<B>``) is never read by the body, so it is dropped,
    but only when evaluating it has no effect: a name, or a value-initialized
    temporary such as ``metal::bool_constant<true>{}``. ``None`` when the
    counts differ or an unnamed argument could have an effect.
    """
    items = [item.strip() for item in split_commas(parameters) if item.strip()]
    if items == ["void"]:
        items = []
    if len(items) != len(arguments):
        return None
    named: list[str] = []
    for item, argument in zip(items, arguments):
        name = declared_name(item)
        if name and name != "void":
            named.append(argument)
        elif _DROPPABLE_ARGUMENT_RE.fullmatch(argument.strip()) is None:
            return None
    return named
