"""Structures with member functions or initial values that a CUDA or HIP device function declares.

``struct Sum { int total = 0; void add(int x) { total += x; } };`` in a function means what it means at file scope,
except that the name ends with the block ([class.local]). The importers lower member functions, constructors, bases and
initial values of the program's structures only, so :func:`place_local_records` runs before parsing and declares such
a structure before the function, as ``<function>_Sum``, the name it would get in the output anyway.

A structure that names a constant or a type of the function stays there, and :func:`refuse_local_records` reports it.
"""

from __future__ import annotations

import re

from ..common_ast import StructNode
from .local_names import (
    _ATTRIBUTES,
    RECORD,
    names_only_types,
    outer_uses,
    visible_names,
)
from .member_definitions import Tokens, _is_scope
from .static_local_memory import _nodes

__all__ = ["place_local_records", "refuse_local_records"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_RECORDS = {"struct", "class", "union"}
_DEVICE = {"__device__", "__global__"}
_LEVELS = 256


def place_local_records(tokens, value, renamed_token, record_at, start_of):
    """``tokens`` with the structures that need it declared before the device function they are in.

    ``value(token)`` is the text of a token and ``renamed_token(token, text)`` a copy of it with another text.
    ``record_at(source, index)`` is the structure whose keyword is at ``index``, and ``start_of(source, tokens, index)``
    the index of the token that starts the declaration at ``index``.
    """

    def definition_at(source, index):
        record = record_at(source, index)
        # ``struct Sum total{};`` declares a variable.
        return None if record is None or _names_a_type(source, record) else record

    for _level in range(_LEVELS):
        source = Tokens(tokens, value)
        if not _RECORDS & set(source.text) or not _DEVICE & set(source.text):
            break
        found = next(
            (
                (name, start, found[0], _block_end(source, found[0]))
                for name, start, opened, closed in _device_functions(source)
                if (found := _records(source, opened, closed, definition_at))
                and any(_needs_program_scope(source, record) for record in found)
                and not _uses_local_names(source, start, found, definition_at)
            ),
            None,
        )
        if found is None:
            break
        tokens = _place(source, tokens, renamed_token, start_of, definition_at, *found)
    return tokens


def refuse_local_records(functions, refuse) -> None:
    """Report the structures of device functions whose member functions or initial values would be lost."""
    for function in functions:
        if not _DEVICE & set(getattr(function, "qualifiers", None) or []):
            continue
        for node in _nodes(function.body):
            if isinstance(node, StructNode) and _has_more_than_members(node):
                refuse(
                    f"the structure '{node.name}' in the function '{function.name}' has member functions or initial "
                    "values and names something that the function declares; declare it at namespace scope"
                )


def _names_a_type(source, record) -> bool:
    """Whether another name comes between the keyword of ``record`` and its own."""
    text, index = source.text, record.keyword + 1
    while index < record.name:
        if _WORD.fullmatch(text[index]) and text[index + 1] != "(":
            return True
        opened = index + 1 if _WORD.fullmatch(text[index]) else index
        index = source.closing(opened) if text[opened] in ("(", "[") else index + 1
        if index is None:
            return True
    return False


def _has_more_than_members(record) -> bool:
    return any(
        getattr(record, field, None)
        for field in ("methods", "constructors", "static_methods", "base_classes")
    ) or any(
        hasattr(member, "body") or getattr(member, "value", None) is not None
        for member in record.members or []
    )


def _device_functions(source):
    """``(name, start, body, end)`` of each device function with a body outside structures, as indices."""
    text, index, start = source.text, 0, 0
    while index < len(text):
        item = text[index]
        if item in ("(", "["):
            index = source.closing(index) or len(text)
            continue
        if item == "{" and not _is_scope(text, start, index):
            closed = source.closing(index) or len(text)
            head = text[start:index]
            name = _function_name(source, start, index)
            if name is not None and _DEVICE & set(head):
                yield name, start, index, closed
            index = closed
            if name is not None:
                start = index
            continue
        index += 1
        if item in (";", "{", "}"):
            start = index


def _function_name(source, start, end):
    """The name before the last parentheses of the declaration, or ``None`` when it declares no function.

    An operator is called ``operator``.
    """
    text, index, name = source.text, start, None
    if text[start : start + 1] == ["template"]:
        _parameters, index = source.template_header(start)
    while index < end:
        if text[index] in _RECORDS | {"enum", "="} and name is None:
            return None
        if text[index] == "(":
            if "operator" in text[start:index]:
                name = "operator"
            elif index > start and _WORD.fullmatch(text[index - 1]):
                name = text[index - 1]
            index = source.closing(index) or end
        else:
            index += 1
    return name


def _records(source, opened, closed, record_at):
    found, index = [], opened + 1
    while index < closed:
        record = record_at(source, index)
        if record is not None:
            found.append(record)
            index = record.closed
        index += 1
    return found


def _needs_program_scope(source, record) -> bool:
    """Whether ``record`` has a base, or a member function or an initial value in its body."""
    text, index = source.text, record.opened + 1
    while index < record.closed:
        if text[index] in ("(", "=", "{") and text[index - 1] not in _ATTRIBUTES:
            return True
        # An array size, a template argument and ``alignas(16)`` may have parentheses of their own.
        behind = None
        if text[index] == "<":
            behind = source.closing_angle(index)
        elif text[index] in ("(", "["):
            behind = source.closing(index)
        index = behind or index + 1
    return bool(record.bases)


def _uses_local_names(source, start, records, record_at) -> bool:
    """Whether a structure of the function at ``start`` names something that the function declares.

    The other structures move with it.
    """
    text = source.text
    for record in records:
        names, types, _same = visible_names(source, start, record.keyword, record_at)
        for index in outer_uses(
            source,
            record.name + 1,
            record.closed + 1,
            record_at,
            (names.keys() | types.keys()) - {text[record.name]},
            [record],
        ):
            found = types if names_only_types(text, index) else names
            if found.get(text[index], RECORD) != RECORD:
                return True
    return False


def _block_end(source, record):
    """The index of the brace that ends the block of ``record``."""
    depth = 0
    for index in range(record.closed + 1, len(source.text)):
        if source.text[index] == "{":
            depth += 1
        elif source.text[index] == "}":
            if depth == 0:
                return index
            depth -= 1
    return len(source.text) - 1


def _place(
    source, tokens, renamed_token, start_of, record_at, function, start, record, block
):
    text, at = source.text, source.at
    name = text[record.name]
    placed = f"{function}_{name}"
    while placed in text:
        placed += "_"
    tokens = list(tokens)
    same = visible_names(source, start, record.keyword, record_at)[2]
    hidden = name if same.get(name) is False else None
    uses = outer_uses(
        source, record.name + 1, block, record_at, {name}, [record], hidden
    )
    for index in (record.name, *uses):
        tokens[at[index]] = renamed_token(tokens[at[index]], placed)
    first, last = at[record.keyword], at[record.closed]
    moved = tokens[first : last + 1]
    semicolon = next(token for token, word in zip(_at(tokens, at), text) if word == ";")
    if text[record.closed + 1] == ";":
        last = at[record.closed + 1]
        left = []
    else:
        # ``struct Sum { ... } sum;`` leaves ``Sum sum;``.
        left = [tokens[at[record.name]]]
    begin = start_of(source, tokens, start)
    return [
        *tokens[:begin],
        *moved,
        semicolon,
        *tokens[begin:first],
        *left,
        *tokens[last + 1 :],
    ]


def _at(tokens, indices):
    return (tokens[index] for index in indices)
