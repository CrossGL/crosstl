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
_TYPES = re.compile(
    r"(unsigned|signed|u?(char|short|int|long|longlong)|bool|float|double|half|u?int(8|16|32|64)|size)([1-4]|_t)?"
    r"|auto|wchar_t|ptrdiff_t|uintptr_t|intptr_t"
)
_TYPE_OF = ("decltype", "typeof", "__typeof__", "__typeof")
_CONTROL = ("for", "if", "while", "switch")
# What comes before a declaration that starts a statement, and before one between brackets.
_STATEMENT_STARTS = (";", "{", "}", ":")
_LIST_STARTS = ("(", ",", "<")


class _Block:
    """The braces of a namespace, a type or a function: its ``name``, ``None`` for a function or a plain block."""

    def __init__(self, text, start, opened):
        header = text[start:opened]
        self.opened, self.closed = opened, len(text)
        self.typedef = "typedef" in header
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
        self.types = self._type_names()
        self.declared, self.ranges, self.members = set(), [], {}
        for index, word in enumerate(self.text):
            declarator = self._declarator(index) if word in names else None
            if declarator is not None:
                self._add(index, *declarator)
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

    def _type_names(self):
        """The names of the program's types, which start a declaration such as ``Data (*first) = &data;``."""
        text = self.text
        types = {block.name for block in self.blocks.values() if block.name} | set(
            self.names
        )
        for index, word in enumerate(text[:-2]):
            if word == "using" and text[index + 2] == "=" or word in _TYPE_KEYWORDS:
                types.add(text[index + 1])
            elif word == "typename":
                types.add(text[index + 1])
            elif word == "typedef":
                types.add(text[text.index(";", index) - 1])
        return types

    def _add(self, index, start, end):
        """Hide the enumeration behind the declarator of ``index``, the tokens from ``start`` to ``end``."""
        self.declared.add(index)
        block, first = self.block_at[index], index
        if not self.in_brackets[start] and not self._is_template_parameter(index):
            if block is None or block.name is not None:
                name = "" if block is None else block.name
                self.members.setdefault(name, set()).add(self.text[index])
            if block is not None and block.record:
                # The functions before a member see it too.
                first = block.opened
        self.ranges.append((self.text[index], first, self._scope_end(end)))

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
                end = self._function_end(index + 2)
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

    def _declarator(self, index):
        """``(start, end)``, the first and the last token of the declarator of ``index``: ``(*Mode)`` for ``Mode`` in
        ``int (*Mode) = &n;``. ``None`` where the name is used and not declared."""
        text = self.text
        if index in self.behind_bodies:
            return index, index
        start = end = index
        grouped = False
        while True:
            while start and text[start - 1] in _QUALIFIERS:
                start -= 1
            suffix = end
            while text[suffix + 1 : suffix + 2] == ["["]:
                suffix = (self.source.closing(suffix + 1) or len(text)) - 1
            if not start or [text[start - 1], *text[suffix + 1 : suffix + 2]] != [
                "(",
                ")",
            ]:
                break
            start, end, grouped = start - 1, suffix + 1, True
        before, after = text[start - 1] if start else ";", text[end + 1 : end + 2]
        if after == ["::"] or before in (".", "->", "::"):
            return None
        if before == ",":
            declares = self._is_later_declarator(start)
        elif before == "}":
            # ``struct { int n; } *Mode;``
            declares = any(
                block.closed == start - 1
                and block.name is not None
                and not block.typedef
                for block in self.blocks.values()
            )
        else:
            declares = self._is_first_declarator(start, after == ["("], grouped)
        return (start, end) if declares else None

    def _is_first_declarator(self, start, called, grouped) -> bool:
        """Whether a type and the start of a declaration come before the declarator at ``start``."""
        text, at = self.text, start - 1
        if at >= 0 and text[at] == ">":
            at = self._before_angles(at)
        at = self._type_of(at)
        if at < 0 or not _WORD.fullmatch(text[at]) or text[at] in _NOT_TYPES:
            return at >= 0 and text[at] in _SPECIFIERS and self._starts_with_type(at)
        if grouped and not self._is_type(text[at]):
            # ``change(Mode);`` and ``change(*Mode);``
            return False
        while at > 1 and text[at - 1] == "::":
            scope = self._type_of(at - 2)
            if not _WORD.fullmatch(text[scope]):
                break
            at = scope
        while at >= 0 and _WORD.fullmatch(text[at]):
            if text[at] in ("return", "case", "throw", "new", "goto", "using"):
                return False
            at -= 1
        before = text[at] if at >= 0 else ";"
        if before in _STATEMENT_STARTS or before.startswith("#"):
            return True
        if before in (">", "::", ")", "]"):
            # ``template <typename T> int Mode(T);``, ``alignas(16) int Mode;`` and ``if (n) int Mode(3);``
            return True
        if before not in _LIST_STARTS:
            return False
        # ``for (int Mode(3); ...)`` and not the argument ``scale * Mode(3)``.
        return not called or text[at - 1 : at] in (["for"], ["if"], ["while"])

    def _starts_with_type(self, at) -> bool:
        """Whether a type comes before the specifiers that end at ``at``: ``int const Mode``."""
        while at >= 0 and self.text[at] in _SPECIFIERS:
            at -= 1
        return at >= 0 and self._is_type(self.text[self._type_of(at)])

    def _is_type(self, word) -> bool:
        return bool(_TYPES.fullmatch(word)) or word in self.types or word in _TYPE_OF

    def _type_of(self, at) -> int:
        """The index of ``decltype`` for the last bracket of ``decltype(first)`` at ``at``, and ``at`` otherwise."""
        if at > 0 and self.text[at] == ")":
            opened = self._opening(at)
            if opened and self.text[opened - 1] in _TYPE_OF:
                return opened - 1
        return at

    def _is_later_declarator(self, index) -> bool:
        """Whether the comma before ``index`` separates the variables of a declaration: ``int first, *Mode;``."""
        text, at = self.text, index - 1
        while at >= 0:
            word = text[at]
            if word in (")", "]", "}"):
                opened = self._opening(at)
                if word == "}" and self._is_block(opened):
                    if self.blocks[opened].name is not None:
                        # The type of ``enum { Off } first, Mode;``.
                        return True
                    break
                at = opened
            elif word == "(":
                # The variables of ``for (int first = 0, Mode = 1; ...)``, and neither arguments nor parameters.
                if text[at - 1] not in _CONTROL:
                    return False
                break
            elif word == "[" or word == "<" and self._is_list(at, index):
                return False
            elif word == "{":
                if not self._is_block(at):
                    return False
                break
            elif (
                word == ";"
                or word.startswith("#")
                or word == ":"
                and not self._is_conditional(at)
            ):
                break
            at -= 1
        return self._is_declaration(at + 1)

    def _is_list(self, opened, index) -> bool:
        """Whether the ``<`` at ``opened`` starts a template list around ``index``, and is no comparison.

        In ``int less = n < 3, Mode = n > 4;`` a ``=`` lies between the two, which only a template's own parameters
        may have.
        """
        text = self.text
        if text[opened - 1] == "template":
            return True
        closed = self.source.closing_angle(opened)
        if closed is None or closed <= index or not _WORD.fullmatch(text[opened - 1]):
            return False
        at = opened + 1
        while at < closed:
            if text[at] == "=":
                return False
            at = self.source.closing(at) if text[at] in ("(", "[", "{") else at + 1
            if at is None:
                return False
        return True

    def _is_conditional(self, colon) -> bool:
        """Whether the ``:`` at ``colon`` belongs to ``test ? first : second``, and not to a label."""
        at, open_colons = colon - 1, 1
        while at >= 0:
            word = self.text[at]
            if word in (")", "]", "}"):
                opened = self._opening(at)
                if word == "}" and self._is_block(opened):
                    return False
                at = opened
            elif word in ("(", "[", "{", ";") or word.startswith("#"):
                return False
            elif word in (":", "?"):
                open_colons += 1 if word == ":" else -1
                if open_colons == 0:
                    return True
            at -= 1
        return False

    def _is_declaration(self, at) -> bool:
        """Whether the statement at ``at`` starts with a type and a name: ``int first`` and not ``first = 1``."""
        text = self.text
        while True:
            if text[at] in _ATTRIBUTES or text[at : at + 2] == ["[", "["]:
                opened = at if text[at] == "[" else at + 1
                at = self.source.closing(opened) or len(text) - 1
            elif text[at] in (*_SPECIFIERS, *_SCOPE_KEYWORDS, "typename"):
                at += 1
            else:
                break
        if text[at] in _TYPE_OF:
            at = (self.source.closing(at + 1) or len(text)) - 1
            if text[at + 1 : at + 2] != ["::"]:
                return True
            at += 2
        if not _WORD.fullmatch(text[at]) or text[at] in _NOT_TYPES:
            return False
        known = self._is_type(text[at])
        while _WORD.fullmatch(text[at]) and _WORD.fullmatch(text[at + 1]):
            at += 1
            known = True
        while text[at + 1] == "::":
            at += 2
            known = known or self._is_type(text[at])
        if text[at + 1] == "<":
            at = (self.source.closing_angle(at + 1) or at + 2) - 2
        return known or (
            text[at + 1] in _QUALIFIERS and bool(_WORD.fullmatch(text[at + 2]))
        )

    def _opening(self, index) -> int:
        """The index of the bracket that the one at ``index`` closes."""
        depth = 0
        for at in range(index, -1, -1):
            if self.text[at] in (")", "]", "}"):
                depth += 1
            elif self.text[at] in ("(", "[", "{"):
                depth -= 1
                if depth == 0:
                    return at
        return 0

    def _is_block(self, opened) -> bool:
        """Whether the brace at ``opened`` starts a block or a type, and not an initial value."""
        before = self.text[opened - 1] if opened else ";"
        return (
            self.blocks[opened].name is not None
            or before in (")", ";", "{", "}", ":", "else", "do", "try", "const")
            or before.startswith("#")
        )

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
        """The index where the scope of the declarator that ends at ``index`` ends."""
        template = self._template_start(index)
        if template is not None:
            closed = self.source.closing_angle(template)
            return self._function_end(closed or index + 1)
        text, depth = self.text, 0
        for at in range(index + 1, len(text)):
            if text[at] in ("(", "[", "{"):
                depth += 1
            elif text[at] in (")", "]", "}"):
                if depth == 0:
                    return at if text[at] == "}" else self._list_end(at)
                depth -= 1
        return len(text)

    def _list_end(self, closed) -> int:
        """The end of the statement or function whose parentheses close at ``closed``."""
        keyword = self._opening(closed) - 1
        if self.text[keyword] == "constexpr":
            keyword -= 1
        if keyword >= 0 and self.text[keyword] in _CONTROL:
            return self._statement_end(keyword)
        return self._function_end(closed + 1)

    def _statement_end(self, index) -> int:
        """The index behind the statement at ``index``, with the statements that it controls."""
        text = self.text
        word = text[index] if index < len(text) else ";"
        if word == "{":
            return self.source.closing(index) or len(text)
        if word in _CONTROL:
            while index < len(text) and text[index] != "(":
                index += 1
            if index == len(text):
                return index
            end = self._statement_end(self.source.closing(index) or len(text))
            if word == "if" and text[end : end + 1] == ["else"]:
                end = self._statement_end(end + 1)
            return end
        if word == "do":
            # ``while (test);`` ends as a statement without a body does.
            return self._statement_end(self._statement_end(index + 1))
        if word in ("case", "default") or text[index + 1 : index + 2] == [":"]:
            while index < len(text) and text[index] != ":":
                index += 1
            return self._statement_end(index + 1)
        while index < len(text) and text[index] != ";":
            if text[index] in ("(", "[", "{"):
                index = self.source.closing(index) or len(text)
            else:
                index += 1
        return index + 1

    def _function_end(self, index) -> int:
        """The end of the function or structure whose parameters end before ``index``."""
        text, initializers = self.text, False
        while index < len(text) and text[index] != ";":
            initializers = initializers or text[index] == ":"
            if text[index] == "{":
                closed = self.source.closing(index) or len(text)
                # ``Data(int Mode) : first{Mode} { ... }``
                if not (initializers and _WORD.fullmatch(text[index - 1])):
                    return closed
                index = closed
            elif text[index] in ("(", "["):
                index = self.source.closing(index) or len(text)
            else:
                index += 1
        return index
