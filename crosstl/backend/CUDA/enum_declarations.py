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

from .member_definitions import Tokens, split_list
from .record_declarations import _SPECIFIERS, _behind_attributes, _on_new_line

__all__ = ["split_enum_declarations"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_BEFORE_BLOCKS = (")", ";", "{", "}", ":", "else", "do", "try")
_RECORD_WORDS = ("enum", "class", "struct")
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


class _Variables:
    """Where a variable, a parameter, a member or an enumerator hides an enumeration of the same name.

    ``int Mode;`` hides ``enum Mode`` up to the end of its block ([basic.scope.hiding]/2). ``enum Mode`` still names the
    enumeration there, and ``Mode`` alone the variable.
    """

    def __init__(self, source, enums, names):
        self.source, self.names = source, names
        text = source.text
        # ``enum Mode { Off, On } Mode;`` declares a variable, and a typedef does not.
        self.behind_bodies = {
            item.closed
            for item in enums
            if item.closed is not None
            and text[item.keyword - 1 : item.keyword] != ["typedef"]
        }
        self.declared = {
            index
            for index, word in enumerate(text)
            if index and word in names and self._is_variable(index)
        }
        self.ranges = [
            (text[index], index, self._scope_end(index)) for index in self.declared
        ]
        for item in enums:
            if item.closed is None:
                continue
            for first, _last in split_list(text, item.opened + 1, item.closed - 1):
                if text[first] in names:
                    self.declared.add(first)
                    if not item.scoped:
                        end = self._scope_end(item.closed - 1)
                        self.ranges.append((text[first], first, end))

    def hides(self, index) -> bool:
        """Whether a variable that is in scope at ``index`` has the name of the token there."""
        name = self.source.text[index]
        return any(
            name == other and first < index < last for other, first, last in self.ranges
        )

    def names_type(self, index) -> bool:
        """Whether the name at ``index`` is the enumeration."""
        text = self.source.text
        before, after = text[index - 1] if index else ";", text[index + 1 : index + 2]
        if index in self.declared or before in (".", "->"):
            return False
        return before in _RECORD_WORDS or after == ["::"] or not self.hides(index)

    def _is_variable(self, index) -> bool:
        text = self.source.text
        before, after = text[index - 1], text[index + 1 : index + 2]
        if index in self.behind_bodies:
            return True
        if after in (["::"], ["("]) and not (after == ["("] and before in self.names):
            return False
        if before in ("*", "&", "&&"):
            return True
        if before == ",":
            return self._is_later_declarator(index)
        return bool(_WORD.fullmatch(before)) and before not in _WORDS_BEFORE_TYPES

    def _is_later_declarator(self, index) -> bool:
        """Whether the comma before ``index`` separates the variables of a declaration: ``int first, Mode;``."""
        text, depth = self.source.text, 0
        if text[index + 1 : index + 2] not in ([";"], [","], ["="], ["["]):
            return False
        for at in range(index - 1, -1, -1):
            if text[at] in (")", "]", "}"):
                depth += 1
            elif text[at] in ("(", "[", "{"):
                if depth == 0:
                    # A block and not the braces of an initial value.
                    return text[at] == "{" and (
                        at == 0 or text[at - 1] in _BEFORE_BLOCKS
                    )
                depth -= 1
            elif text[at] == ";" and depth == 0:
                return True
        return True

    def _scope_end(self, index):
        """The index where the scope of the variable declared at ``index`` ends."""
        text, depth = self.source.text, 0
        for at in range(index + 1, len(text)):
            if text[at] in ("(", "[", "{"):
                depth += 1
            elif text[at] in (")", "]", "}"):
                if depth == 0:
                    return at if text[at] == "}" else self._statement_end(at + 1)
                depth -= 1
        return len(text)

    def _statement_end(self, index):
        """The end of the function, loop or statement after the parentheses that declare a variable."""
        text = self.source.text
        while index < len(text) and text[index] != ";":
            if text[index] == "{":
                return self.source.closing(index) or len(text)
            index = (
                self.source.closing(index) if text[index] in ("(", "[") else index + 1
            ) or len(text)
        return index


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
    variables = _Variables(source, found, defined)
    kept = set() if members else _in_records(text)
    removed, inserted, names = set(), {}, set(text)
    renamed = {}
    for item in found:
        if item.closed is None and item.name is not None and variables.hides(item.name):
            name = text[item.name]
            if name not in renamed:
                renamed[name] = _unused(f"{name}_type", names)
    replaced = {
        at[index]: lexed(renamed[word])
        for index, word in enumerate(text)
        if word in renamed and variables.names_type(index)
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
        inserted[at[closed]] = lexed(f"; {specifiers} {renamed.get(name, name)} ")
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
