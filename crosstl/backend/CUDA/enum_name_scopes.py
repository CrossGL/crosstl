"""Where a variable, a function, a member or an enumerator hides an enumeration of the same name.

``int Mode;`` hides ``enum Mode`` up to the end of its block ([basic.scope.hiding]/2). ``enum Mode`` still names the
enumeration there, and ``Mode`` alone the variable. Behind ``::``, the scope on its left decides which of them the name
is.
"""

from __future__ import annotations

import re

from .member_definitions import split_list
from .record_declarations import _SPECIFIERS

__all__ = ["EnumNameScopes"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_TYPE_KEYWORDS = ("enum", "class", "struct")
_SCOPE_KEYWORDS = ("namespace", "struct", "class", "union", "enum")
_ATTRIBUTES = ("alignas", "__attribute__", "__declspec", "__align__")
_QUALIFIERS = ("*", "&", "&&", "const", "volatile", "__restrict__", "__restrict")
_NOT_TYPES = _SPECIFIERS | {
    *("enum", "class", "struct", "union", "typedef", "typename", "using", "friend"),
    *("return", "case", "else", "do", "new", "delete", "throw", "goto", "operator"),
    *("sizeof", "alignof", "and", "or", "not", "namespace", "public", "private"),
    *("protected", "virtual", "explicit", "template", "co_return", "co_yield"),
    *("__host__", "__forceinline__", "__inline__", "__global__", "kernel", "__kernel"),
    *("read_only", "write_only", "read_write"),
}
# What comes before a declaration that starts a statement, and before one between brackets.
_STATEMENT_STARTS = (";", "{", "}", ":")
_LIST_STARTS = ("(", ",", "<")


class _Block:
    """The braces of a namespace, a type or a function: its ``name``, ``None`` for a function or a plain block."""

    def __init__(self, text, start, opened):
        header = text[start:opened]
        self.opened, self.closed = opened, len(text)
        self.name, self.bases, self.record = None, (), False
        at = next(
            (at for at, word in enumerate(header) if word in _SCOPE_KEYWORDS), None
        )
        if at is None or any(
            word == "(" and header[index - 1] not in _ATTRIBUTES
            for index, word in enumerate(header)
            if index > at and header[index - 1] != "("
        ):
            return
        names, colon = header[at:], len(header) - at
        if ":" in names:
            colon = names.index(":")
        words = [
            word
            for index, word in enumerate(names[:colon])
            if _WORD.fullmatch(word)
            and word not in _SCOPE_KEYWORDS + _ATTRIBUTES + ("final",)
            and not (word.startswith("__") and word.endswith("__"))
            and names[index - 1] not in ("(", "::")
        ]
        if len(words) > 1 or text[opened - 1] in ("=", "]"):
            # The initial value of a variable: ``enum Mode modes[] = {On}`` and ``struct Data data{1}``.
            return
        self.name = words[0] if words else ""
        self.record = names[0] in ("struct", "class", "union")
        if self.record:
            self.bases = tuple(filter(_WORD.fullmatch, names[colon:]))


class EnumNameScopes:
    """The meaning of the ``names`` of enumerations in a program; ``enums`` are its enumerations with their bodies."""

    def __init__(self, source, enums, names):
        self.source, self.text, self.names = source, source.text, names
        self.block_at, self.in_brackets = [], []
        self.blocks = {}
        self._read_blocks()
        # ``enum Mode { Off, On } Mode;`` declares a variable, and a typedef does not.
        self.behind_bodies = {
            item.closed
            for item in enums
            if self.text[item.keyword - 1 : item.keyword] != ["typedef"]
        }
        self.declared, self.ranges, self.members = set(), [], {}
        for index, word in enumerate(self.text):
            if index and word in names and self._declares(index):
                self._add(index)
        for item in enums:
            for first, _last in split_list(self.text, item.opened + 1, item.closed - 1):
                if self.text[first] in names:
                    self._add_enumerator(item, first)
        self._add_members()

    def hides(self, index) -> bool:
        """Whether something else than an enumeration has the name of the token at ``index`` there."""
        name = self.text[index]
        return any(
            name == other and first < index < last for other, first, last in self.ranges
        )

    def names_type(self, index) -> bool:
        """Whether the name at ``index`` is the enumeration."""
        before = self.text[index - 1] if index else ";"
        if index in self.declared or before in (".", "->"):
            return False
        if before in _TYPE_KEYWORDS:
            return True
        if before == "::":
            return self.text[index] not in self.members.get(self._scope(index), ())
        return self.text[index + 1 : index + 2] == ["::"] or not self.hides(index)

    def _read_blocks(self):
        text, blocks, brackets, start = self.text, [], 0, 0
        for index, word in enumerate(text):
            if word == "}" and blocks:
                block, brackets = blocks.pop()
                block.closed = index
            self.block_at.append(blocks[-1][0] if blocks else None)
            self.in_brackets.append(brackets > 0)
            if word == "{":
                block = _Block(text, start, index)
                self.blocks[index] = block
                blocks.append((block, brackets))
                brackets = 0
            elif word in ("(", "["):
                brackets += 1
            elif word in (")", "]"):
                brackets -= 1
            if word in ("{", "}", ";") or word.startswith("#"):
                start = index + 1

    def _add(self, index):
        self.declared.add(index)
        block, first = self.block_at[index], index
        if not self.in_brackets[index] and not self._is_template_parameter(index):
            if block is None or block.name is not None:
                name = "" if block is None else block.name
                self.members.setdefault(name, set()).add(self.text[index])
            if block is not None and block.record:
                # The functions before a member see it too.
                first = block.opened
        self.ranges.append((self.text[index], first, self._scope_end(index)))

    def _add_enumerator(self, item, index):
        name, block = self.text[index], self.block_at[item.keyword]
        self.declared.add(index)
        if item.name is not None:
            self.members.setdefault(self.text[item.name], set()).add(name)
        if not item.scoped:
            if block is None or block.name is not None:
                owner = "" if block is None else block.name
                self.members.setdefault(owner, set()).add(name)
            self.ranges.append((name, index, self._scope_end(item.closed - 1)))

    def _add_members(self):
        """The members of a base in the types derived from it, and those of a type in ``int Data::get() { ... }``."""
        text = self.text
        for block in self.blocks.values():
            for base in block.bases:
                inherited = self.members.get(base, set())
                self.members.setdefault(block.name, set()).update(inherited)
                self.ranges.extend(
                    (name, block.opened, block.closed) for name in inherited
                )
        records = {block.name for block in self.blocks.values() if block.record}
        for index, word in enumerate(text):
            if (
                word == "::"
                and text[index + 2 : index + 3] == ["("]
                and self._scope(index + 1) in records
                and (self.block_at[index] is None or self.block_at[index].name)
            ):
                end = self._statement_end(index + 2)
                self.ranges.extend(
                    (name, index + 2, end)
                    for name in self.members.get(self._scope(index + 1), ())
                )

    def _scope(self, index) -> str:
        """The scope before the ``::`` in front of ``index``, ``""`` for the program's."""
        at = index - 2
        if at >= 0 and self.text[at] == ">":
            at = self._before_angles(at)
        name = self.text[at] if at >= 0 else ""
        if not _WORD.fullmatch(name) or name in _NOT_TYPES:
            return ""
        return name

    def _before_angles(self, index) -> int:
        """The index before the ``<`` of the ``>`` at ``index``."""
        depth = 0
        while index >= 0 and self.text[index] not in (";", "{", "}"):
            word = self.text[index]
            depth += word.count(">") if set(word) == {">"} else -(word == "<")
            index -= 1
            if depth <= 0:
                break
        return index

    def _declares(self, index) -> bool:
        text = self.text
        after = text[index + 1 : index + 2]
        if index in self.behind_bodies:
            return True
        if after == ["::"] or text[index - 1] in (".", "->", "::"):
            return False
        if text[index - 1] == ",":
            return after in (
                [[mark] for mark in ";,=[({"]
            ) and self._is_later_declarator(index)
        at = index - 1
        while at >= 0 and text[at] in _QUALIFIERS:
            at -= 1
        if at >= 0 and text[at] == ">":
            at = self._before_angles(at)
        if at < 0 or not _WORD.fullmatch(text[at]) or text[at] in _NOT_TYPES:
            return False
        while at > 1 and text[at - 1] == "::" and _WORD.fullmatch(text[at - 2]):
            at -= 2
        while at >= 0 and _WORD.fullmatch(text[at]):
            if text[at] in ("return", "case", "throw", "new", "goto", "using"):
                return False
            at -= 1
        start = text[at] if at >= 0 else ";"
        if start in _STATEMENT_STARTS or start.startswith("#") or start in (">", "::"):
            return True
        # ``alignas(16) int Mode;`` and ``if (n) int Mode(3);`` against ``(n) Mode``.
        return start in (")", "]") or (start in _LIST_STARTS and after != ["("])

    def _is_later_declarator(self, index) -> bool:
        """Whether the comma before ``index`` separates the variables of a declaration: ``int first, Mode;``."""
        text, depth = self.text, 0
        for at in range(index - 1, -1, -1):
            if text[at] in (")", "]", "}"):
                depth += 1
            elif text[at] in ("(", "[", "{"):
                if depth == 0:
                    # A block and not the braces of an initial value.
                    return text[at] == "{" and (
                        at == 0
                        or self.blocks[at].name is not None
                        or text[at - 1] in (")", ";", "{", "}", ":", "else", "do")
                    )
                depth -= 1
            elif text[at] == ";" and depth == 0:
                return True
        return True

    def _is_template_parameter(self, index) -> bool:
        return self._template_start(index) is not None

    def _template_start(self, index):
        """The index of the ``<`` in ``template <int Mode>``, or ``None`` for another declaration."""
        for at in range(index - 1, 0, -1):
            if self.text[at] in (";", "{", "}", "(", ")"):
                return None
            if self.text[at] == "<" and self.text[at - 1] == "template":
                return at
        return None

    def _scope_end(self, index) -> int:
        """The index where the scope of what is declared at ``index`` ends."""
        template = self._template_start(index)
        if template is not None:
            closed = self.source.closing_angle(template)
            return self._statement_end(closed or index + 1)
        text, depth = self.text, 0
        for at in range(index + 1, len(text)):
            if text[at] in ("(", "[", "{"):
                depth += 1
            elif text[at] in (")", "]", "}"):
                if depth == 0:
                    return at if text[at] == "}" else self._statement_end(at + 1)
                depth -= 1
        return len(text)

    def _statement_end(self, index) -> int:
        """The end of the function, loop or statement after the parentheses that declare a variable."""
        text, initializers = self.text, False
        while index < len(text) and text[index] != ";":
            initializers = initializers or text[index] == ":"
            if text[index] == "{":
                closed = self.source.closing(index) or len(text)
                # ``Data(int Mode) : first{Mode} { ... }``
                if not (initializers and _WORD.fullmatch(text[index - 1])) and text[
                    closed : closed + 1
                ] != ["else"]:
                    return closed
                index = closed
            elif text[index] in ("(", "["):
                index = self.source.closing(index) or len(text)
            else:
                index += 1
        return index
