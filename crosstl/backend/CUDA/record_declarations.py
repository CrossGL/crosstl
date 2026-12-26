"""Variables declared together with their structure: ``__constant__ struct Params { int nx, ny; } P;``.

A specifier or a memory space in front of the structure belongs to the variables ([dcl.pre], C11 6.7), so the parsers
of CUDA, HIP and OpenCL C, which read a structure from its keyword, would lose it. :func:`split_record_declarations`
runs before parsing and declares the structure first, with a name where it has none:

.. code-block:: c++

    __constant__ struct { int nx, ny; } P;     struct P_type { int nx, ny; };  __constant__ struct P_type P;

Without such a word the parsers of HIP and OpenCL C read the declaration themselves, and a structure that :mod:`.nested_records` names
keeps its form too. A typedef declares types and no variables. ``using dim = struct { int rows; };`` becomes ``struct dim { int rows; };``.
"""

from __future__ import annotations

import re

from .member_definitions import Tokens

__all__ = ["split_record_declarations"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_KEYWORDS = ("struct", "class", "union")
_SPECIFIERS = frozenset(
    "static const constexpr volatile inline extern register __constant__ __device__ __shared__ __managed__ "
    "constant __constant local __local private __private global __global".split()
)


def _body(source, index):
    """``(name index, start of the body, index behind it)`` of the structure whose keyword is at ``index``."""
    text = source.text
    at, name = index + 1, None
    while at < len(text) and text[at] != "{":
        if text[at] in ("(", "["):
            at = source.closing(at)
            if at is None:
                return None
            continue
        if not _WORD.fullmatch(text[at]):
            return None
        if text[at + 1 : at + 2] != ["("]:
            name = at
        at += 1
    closed = source.closing(at) if at < len(text) else None
    return None if closed is None else (name, at, closed)


def _behind_attributes(source, index):
    """The index behind the ``__attribute__((packed))`` of a structure whose body ends before ``index``."""
    text = source.text
    while text[index : index + 2] in (["__attribute__", "("], ["__attribute", "("]):
        closed = source.closing(index + 1)
        if closed is None:
            break
        index = closed
    return index


def _statement_end(source, index):
    """The index of the ``;`` that ends the declarators from ``index``."""
    text = source.text
    while index < len(text) and text[index] != ";":
        index = source.closing(index) if text[index] in ("(", "[", "{") else index + 1
        if index is None:
            return None
    return index if index < len(text) else None


def _on_new_line(source, index, value):
    """Whether a line break is between a word and the one before it, as after a directive, which ends without ``;``."""
    between = source.tokens[source.at[index - 1] + 1 : source.at[index]]
    return any("\n" in value(token) for token in between)


def _loses_variables(source, index, closed):
    """Whether CUDA's parser loses a part of a declaration without specifiers: at program scope, or an initial value."""
    text = source.text
    if text[:index].count("{") == text[:index].count("}"):
        return True
    return bool({"=", "{"} & set(text[closed : _statement_end(source, closed)]))


def split_record_declarations(tokens, value, lexed, *, plain=False):
    """``tokens`` with each structure that declares variables on its own.

    ``value(token)`` is the text of a token and ``lexed(text)`` gives the tokens of a text. With ``plain``, structures
    without specifiers whose variables CUDA's parser would lose are declared first too.
    """
    source = Tokens(tokens, value)
    text = source.text
    if not any(word in text for word in _KEYWORDS):
        return tokens
    moved, inserted, index = set(), {}, 0
    names = set(text)
    while index < len(text):
        if text[index] not in _KEYWORDS or (index and text[index - 1] in ("<", ",")):
            index += 1
            continue
        found = _body(source, index)
        if found is None:
            index += 1
            continue
        name, opened, closed = found
        closed = _behind_attributes(source, closed)
        if (
            name is None
            and text[index - 1 : index] == ["="]
            and text[max(index - 3, 0) : index - 2] == ["using"]
            and text[closed : closed + 1] == [";"]
        ):
            moved.update(source.at[item] for item in (index - 3, index - 2, index - 1))
            inserted[source.at[opened]] = lexed(text[index - 2])
            index = closed
            continue
        start = index
        while start and text[start - 1] in _SPECIFIERS:
            start -= 1
        before = text[start - 1] if start else ";"
        declares = closed < len(text) and (
            _WORD.fullmatch(text[closed]) or text[closed] == "*"
        )
        if (
            not declares
            or before in ("typedef", "enum", "friend")
            or (
                _WORD.fullmatch(before)
                and before != "else"
                and not _on_new_line(source, start, value)
            )
            or _statement_end(source, closed) is None
            or (
                all(word == "volatile" for word in text[start:index])
                and not (plain and _loses_variables(source, index, closed))
            )
        ):
            index = closed
            continue
        if name is None:
            declared = next(word for word in text[closed:] if _WORD.fullmatch(word))
            spelled = f"{declared}_type"
            while spelled in names:
                spelled += "_"
            names.add(spelled)
            inserted[source.at[opened]] = lexed(spelled)
        else:
            spelled = text[name]
        specifiers = " ".join(text[start:index] if plain else text[start : index + 1])
        moved.update(source.at[item] for item in range(start, index))
        inserted[source.at[closed]] = [
            *lexed(";"),
            *lexed(f"{specifiers} {spelled} ".lstrip()),
        ]
        index = closed
    if not inserted:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (*inserted.get(index, ()), *(() if index in moved else (token,)))
    ]
