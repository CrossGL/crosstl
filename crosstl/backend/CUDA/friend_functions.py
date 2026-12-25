"""Friend functions that a CUDA or HIP structure defines in its body, as functions of the program.

``struct V { friend __device__ V operator-(const V& a) { ... } };`` defines a function outside the structure
([class.friend]p6). :func:`place_friend_functions` runs before parsing and writes each such definition behind its
structure, where the names of the structure's own types and constants are replaced by what they stand for. A friend of a
class template becomes a template with the same parameters. A friend for the host that takes an object of the standard
library, such as an output operator, is left out: no device code can call it.
"""

from __future__ import annotations

from .member_definitions import Tokens, is_for_device

__all__ = ["place_friend_functions"]


def _friends(source, record):
    """``(start, end, kept)`` of each definition of a friend function in the body of ``record``."""
    text, index = source.text, record.opened + 1
    start = index
    while index < record.closed:
        item = text[index]
        if item in (";", ":") and text[index - 1 : index + 2] != [":", ":"]:
            index = start = index + 1
        elif item == "{":
            end = source.closing(index) or record.closed
            words = text[start:index]
            if "friend" in words and "(" in words:
                yield start, end, is_for_device(words) or "std" not in words
            index = start = end
        elif item in ("(", "["):
            index = source.closing(index) or record.closed
        else:
            index += 1


def place_friend_functions(
    tokens, value, lexed, records, names_of, spelled_out, start_of
):
    """``tokens`` with the friend functions of ``records(source)`` behind their structures.

    ``names_of(source, record)`` maps the types and constants of a structure to what they stand for,
    ``spelled_out(name, names)`` writes one of them, and ``start_of(source, index)`` is the index of the first word of
    the declaration of the structure whose keyword is at ``index``.
    """
    source = Tokens(tokens, value)
    text, at = source.text, source.at
    if "friend" not in text:
        return tokens
    removed, behind = set(), {}
    for record in records(source):
        name, first = text[record.name], start_of(source, record.keyword)
        parameters, header_end = source.template_header(first)
        scoped = names_of(source, record)
        moved = []
        for start, end, kept in _friends(source, record):
            if parameters and text[start] == "template":
                continue
            following = at[end] if end < len(at) else len(tokens)
            removed.update(range(at[start], following))
            if not kept:
                continue
            if parameters:
                moved += tokens[at[first] : at[header_end]]
            for index in range(start, end):
                item, before = text[index], text[index - 1]
                if item == "friend":
                    continue
                if parameters and item == name and text[index + 1] != "<":
                    moved += lexed(f"{name} < {' , '.join(parameters)} >")
                elif item in scoped and before not in (".", "->", "::"):
                    moved += lexed(spelled_out(item, scoped))
                else:
                    last = at[index + 1] if index + 1 < end else at[index] + 1
                    moved += tokens[at[index] : last]
        if moved:
            closing = text.index(";", record.closed)
            behind[at[closing]] = moved
    if not removed:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (
            *(() if index in removed else (token,)),
            *behind.get(index, ()),
        )
    ]
