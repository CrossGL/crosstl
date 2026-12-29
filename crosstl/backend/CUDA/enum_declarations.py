"""Variables declared together with their enumeration, and ``enum Mode`` as the name of a type.

:func:`split_enum_declarations` runs before parsing, as :func:`~.record_declarations.split_record_declarations` does for
structures. It declares an enumeration before its variables, with a name where it has none, and then uses its name
alone, which means the same in C++ ([dcl.type.elab]):

.. code-block:: c++

    static enum { Off, On } mode = On;     enum mode_type { Off, On };  static mode_type mode = On;
    enum Mode next(enum Mode mode);        Mode next(Mode mode);
    int Mode = 1;  enum Mode next = On;    int Mode = 1;  Mode_type next = On;

A declaration without the enumerators, ``enum Mode : int;``, goes away when the program has one with them.
"""

from __future__ import annotations

import re

from .enum_name_scopes import EnumNameScopes
from .member_definitions import Tokens
from .record_declarations import _SPECIFIERS, _behind_attributes, _on_new_line

__all__ = ["split_enum_declarations"]

_WORD = re.compile(r"[A-Za-z_]\w*")


class _Enum:
    """An ``enum`` in the program: the indices of its keyword, its name and its body, ``None`` without one."""

    def __init__(self, source, keyword):
        text, at = source.text, keyword + 1
        self.keyword = keyword
        self.scoped = text[at : at + 1] in (["class"], ["struct"])
        at += self.scoped
        while text[at + 1 : at + 2] == ["::"]:
            at += 2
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


def _unused(name, names) -> str:
    while name in names:
        name += "_"
    names.add(name)
    return name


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
    scopes = EnumNameScopes(
        source, [item for item in found if item.closed is not None], defined
    )
    kept = set() if members else _in_records(text)
    removed, inserted, names = set(), {}, set(text)
    renamed = {}
    for item in found:
        if item.closed is None and item.name is not None and scopes.hides(item.name):
            name = text[item.name]
            if name not in renamed:
                renamed[name] = _unused(f"{name}_type", names)
    replaced = {
        at[index]: lexed(renamed[word])
        for index, word in enumerate(text)
        if word in renamed and scopes.names_type(index)
    }
    for item in found:
        name = None if item.name is None else text[item.name]
        if item.closed is None:
            if name not in defined or item.scoped and not item.opaque:
                continue
            if not item.opaque:
                removed.add(at[item.keyword])
            elif (
                item.keyword == 0
                or text[item.keyword - 1] in (";", "}", "{")
                or text[item.keyword - 1].startswith("#")
                or _on_new_line(source, item.keyword, value)
            ):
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
            name = _unused(f"{declared}_type", names)
            inserted[at[item.end]] = lexed(name)
        start -= typedef
        removed.update(at[start : item.keyword])
        specifiers = " ".join(text[start : item.keyword])
        if name in renamed:
            name = renamed[name]
        inserted[at[closed]] = lexed(f"; {specifiers} {name} ")
    if not removed and not inserted and not replaced:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (
            *inserted.get(index, ()),
            *(() if index in removed else replaced.get(index, (token,))),
        )
    ]
