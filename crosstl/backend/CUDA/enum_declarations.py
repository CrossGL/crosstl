"""Variables declared together with their enumeration, and ``enum Mode`` as the name of a type.

:func:`split_enum_declarations` runs before parsing, as :func:`~.record_declarations.split_record_declarations` does for
structures. It declares an enumeration before its variables, with a name where it has none, and then uses its name
alone, which means the same in C++ ([dcl.type.elab]):

.. code-block:: c++

    static enum { Off, On } mode = On;     enum mode_type { Off, On };  static mode_type mode = On;
    enum Mode next(enum Mode mode);        Mode next(Mode mode);

A declaration without the enumerators, ``enum Mode : int;``, goes away when the program has one with them.
"""

from __future__ import annotations

import re

from .member_definitions import Tokens
from .record_declarations import _SPECIFIERS, _behind_attributes

__all__ = ["split_enum_declarations"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_WORDS_BEFORE_TYPES = _SPECIFIERS | {
    *("enum", "class", "struct", "typedef", "typename", "using", "friend", "new"),
    *("return", "case", "else", "do", "__host__", "__forceinline__", "__inline__"),
    *("kernel", "__kernel", "read_only", "write_only", "read_write", "__global__"),
}


class _Enum:
    """An ``enum`` in the program: the indices of its keyword, its name and its body, ``None`` without one."""

    def __init__(self, source, keyword):
        text, at = source.text, keyword + 1
        self.keyword = keyword
        self.scoped = text[at : at + 1] in (["class"], ["struct"])
        at += self.scoped
        self.name = at if at < len(text) and _WORD.fullmatch(text[at]) else None
        at += self.name is not None
        self.end = at
        if text[at : at + 1] == [":"]:
            while at < len(text) and text[at] not in ("{", ";", "(", ")", "}"):
                at += 1
        self.opened = at if text[at : at + 1] == ["{"] else None
        self.closed = source.closing(at) if self.opened is not None else None
        # ``enum Mode : int;``
        self.opaque = self.opened is None and text[at : at + 1] == [";"]
        self.stop = at


def _declared_as_variables(text, names):
    """The ``names`` that also seem to name a variable: after ``enum mode mode;``, ``mode`` alone is no type."""
    return {
        word
        for index, word in enumerate(text)
        if index
        and word in names
        and text[index + 1 : index + 2] not in (["::"], ["("])
        and (
            text[index - 1] in ("*", "&")
            or (
                _WORD.fullmatch(text[index - 1])
                and text[index - 1] not in _WORDS_BEFORE_TYPES
            )
        )
    }


def _in_records(text):
    """The indices of the words directly inside the body of a structure."""
    inside, records, start = set(), [], 0
    for index, word in enumerate(text):
        if records and records[-1]:
            inside.add(index)
        if word == "{":
            header = text[start:index]
            records.append(
                "(" not in header
                and "enum" not in header
                and bool({"struct", "class", "union"} & set(header))
            )
        elif word == "}" and records:
            records.pop()
        if word in ("{", "}", ";"):
            start = index + 1
    return inside


def split_enum_declarations(tokens, value, lexed, *, members=True):
    """``tokens`` with each enumeration declared on its own and named without ``enum`` where it is used.

    ``value(token)`` is the text of a token and ``lexed(text)`` gives the tokens of a text. Without ``members``, a
    member declared together with its enumeration keeps its form, which HIP's parser reads itself.
    """
    source = Tokens(tokens, value)
    text, at = source.text, source.at
    if "enum" not in text:
        return tokens
    found = [
        _Enum(source, index)
        for index, word in enumerate(text)
        if word == "enum" and index + 1 < len(text)
    ]
    defined = {
        text[item.name]
        for item in found
        if item.closed is not None and item.name is not None
    }
    hidden = _declared_as_variables(text, defined)
    kept = set() if members else _in_records(text)
    removed, inserted, names = set(), {}, set(text)
    for item in found:
        name = None if item.name is None else text[item.name]
        if item.closed is None:
            if name not in defined or name in hidden or item.scoped and not item.opaque:
                continue
            if not item.opaque:
                removed.add(at[item.keyword])
            elif text[item.keyword - 1 : item.keyword] in ([], [";"], ["}"], ["{"]):
                removed.update(at[item.keyword : item.stop + 1])
            continue
        closed = _behind_attributes(source, item.closed)
        start = item.keyword
        while start and text[start - 1] in _SPECIFIERS:
            start -= 1
        typedef = text[start - 1 : start] == ["typedef"]
        declares = closed < len(text) and (
            _WORD.fullmatch(text[closed]) or text[closed] in ("*", "&")
        )
        # The parsers read a typedef of an enumeration without a name, or whose name nothing else uses.
        if (
            not declares
            or item.keyword in kept
            or (typedef and (name is None or text.count(name) == 1))
        ):
            continue
        if typedef and name in text[closed : text.index(";", closed)]:
            if text[closed + 1] == ";":
                # ``typedef enum Mode { Off, On } Mode;`` names the type as the enumeration does.
                removed.update((at[start - 1], at[closed]))
            continue
        if name is None:
            declared = next(
                word
                for word in text[closed:]
                if _WORD.fullmatch(word) and word not in _SPECIFIERS
            )
            name = f"{declared}_type"
            while name in names:
                name += "_"
            names.add(name)
            inserted[at[item.end]] = lexed(name)
        start -= typedef
        removed.update(at[start : item.keyword])
        specifiers = " ".join(text[start : item.keyword])
        inserted[at[closed]] = lexed(f"; {specifiers} {name} ")
    if not removed and not inserted:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (*inserted.get(index, ()), *(() if index in removed else (token,)))
    ]
