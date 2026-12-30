"""What the names in the text of a CUDA or HIP function refer to, for a structure that moves out of it.

:func:`visible_names` are the names that a function declares and that a place in it sees, and :func:`outer_uses` the
places in a part of the function that name something declared outside that part. Both follow blocks, parameters, the
statements that ``for`` and ``if`` control, and structures, whose members their functions see from the start
([basic.scope], [class.mem]p6). A variable hides a structure or an enumeration of the same block, which ``struct S`` and
``S::`` still name ([basic.scope.hiding]p2).
"""

from __future__ import annotations

import re

from .record_declarations import _SPECIFIERS

__all__ = ["RECORD", "names_only_types", "outer_uses", "visible_names"]

# What a name is: a variable or a function is no type, and a structure with a body is a type of its own.
RECORD = "structure"

_WORD = re.compile(r"[A-Za-z_]\w*")
_RECORDS = ("struct", "class", "union")
_CONTROL = ("for", "if", "while", "switch", "catch")
_NOT_DECLARED = ("=", ",", ";", "(", ")", "[", "{", ":")
_POINTERS = ("*", "&", "&&", "const", "volatile", "__restrict__", "__restrict")
_BEFORE_TYPES = _SPECIFIERS | set(
    "typedef typename explicit virtual friend mutable thread_local __host__ __forceinline__ __inline__ __noinline__ "
    "__global__ __kernel kernel".split()
)
_ATTRIBUTES = ("alignas", "__align__", "__attribute__", "__declspec")
_TYPE_OF = ("decltype", "typeof", "__typeof__", "__typeof")
_BUILTIN = frozenset(
    "unsigned signed char short int long float double bool void auto half".split()
)
_NO_TYPES = frozenset(
    "return case else do new delete throw goto operator sizeof alignof decltype not and or namespace public private "
    "protected using break continue default co_return co_yield this true false nullptr".split()
)
# What comes before a brace that starts a block, and not the initial value of an object.
_BEFORE_BLOCKS = frozenset(
    ") ; { } : else do try const noexcept override final mutable".split()
)


class _Frame:
    """A part of the text with declarations: ``names`` maps each to :data:`RECORD` or to whether it is a type.

    ``types`` are the types among them, with those that a variable hides.
    """

    def __init__(self, kind, names=None, statement=0):
        self.kind, self.names, self.statement = kind, names or {}, statement
        self.types = {name: is_type for name, is_type in self.names.items() if is_type}

    def declare(self, name, is_type):
        if is_type:
            self.types[name] = is_type
            if self.names.get(name) is False:
                return
        self.names[name] = is_type


def names_only_types(text, index) -> bool:
    """Whether the name at ``index`` finds a type that a variable hides: ``struct S``, ``enum E`` or ``S::x``."""
    return text[index + 1 : index + 2] == ["::"] or text[index - 1] in (
        *_RECORDS,
        "enum",
    )


def visible_names(source, start, end, record_at) -> tuple:
    """The names that the function whose declaration is at ``start`` declares and that are in scope at ``end``.

    ``(names, types, same)``, the first two as in :class:`_Frame`, and the names of the block of ``end`` alone.
    """
    walk = _Walk(source, record_at, None)
    walk.frames = [_Frame("record", None, start)]
    walk.run(start, end)
    names, types = {}, {}
    for frame in walk.frames[1:]:
        names.update(frame.names)
        types.update(frame.types)
    return names, types, walk.frames[-1].names


def outer_uses(source, start, end, record_at, names, opened=(), hidden=None) -> list:
    """The indices from ``start`` to ``end`` where one of ``names`` refers to a declaration outside this part.

    ``opened`` are the structures whose bodies start in it and whose keywords do not. ``hidden`` is the name of the first
    of them when a variable hides it behind its body.
    """
    walk = _Walk(source, record_at, frozenset(names))
    walk.records = {record.opened: record for record in opened}
    walk.frames = [_Frame("block", None, start)]
    if hidden is not None:
        behind = opened[0].closed + 1
        walk.run(start, behind)
        walk.frames[0].names[hidden] = False
        start = behind
    walk.run(start, end)
    return walk.uses


class _Walk:
    def __init__(self, source, record_at, names):
        self.source, self.text, self.record_at = source, source.text, record_at
        self.wanted = names
        self.records, self.enums, self.uses = {}, {}, []

    def run(self, index, end):
        text = self.text
        while index < end:
            word, frame = text[index], self.frames[-1]
            if word == "(":
                kind = "declarations" if self._declares_inside(index) else "values"
                self.frames.append(_Frame(kind, None, index + 1))
            elif word == ")":
                self._close(("declarations", "values"))
            elif word == "{":
                self._open(index)
            elif word == "}":
                self._close_brace(index)
            elif word == ";":
                self._end_statement()
                self.frames[-1].statement = index + 1
            elif word == "," and frame.kind == "declarations":
                if not self._in_angles(frame.statement, index):
                    frame.statement = index + 1
            elif word == ":" and text[index - 1] in ("public", "private", "protected"):
                frame.statement = index + 1
            elif word == ":" and text[frame.statement] in ("case", "default"):
                frame.statement = index + 1
            elif word == "template":
                names, behind = self.source.template_header(index)
                self.frames.append(
                    _Frame("statement", dict.fromkeys(names, True), behind)
                )
            elif word in _RECORDS and (record := self.record_at(self.source, index)):
                self.records[record.opened] = record
                frame.declare(text[record.name], RECORD)
                index = record.name
            elif word == "enum" and (enum := _enum(self.source, index)):
                name, opened, scoped = enum
                self.enums[opened] = scoped
                if name is not None:
                    frame.declare(text[name], True)
                    index = name
            elif _WORD.fullmatch(word):
                self._name(index)
            index += 1

    def _name(self, index):
        text, name, frame = self.text, self.text[index], self.frames[-1]
        if self.wanted is not None and name not in self.wanted:
            return
        before = text[index - 1]
        if before in (".", "->", "::"):
            return
        if frame.kind in ("enum", "enum class") and before in ("{", ","):
            if frame.kind == "enum":
                self._outside_enum().names[name] = False
            return
        if frame.kind in ("block", "record", "statement", "declarations"):
            is_type = _declares(self.source, frame.statement, index)
            if is_type is not None:
                frame.declare(name, is_type)
                return
        only_types = names_only_types(text, index)
        if any(
            name in (scope.types if only_types else scope.names)
            for scope in self.frames
        ):
            return
        self.uses.append(index)

    def _outside_enum(self):
        return next(
            frame for frame in reversed(self.frames) if "enum" not in frame.kind
        )

    def _declares_inside(self, index) -> bool:
        """Whether the parenthesis at ``index`` contains parameters, or the declarations of a ``for`` or an ``if``."""
        text, frame, before = self.text, self.frames[-1], self.text[index - 1]
        if before in _CONTROL or text[index - 2 : index] == ["if", "constexpr"]:
            return True
        if before == "]":
            opened = self._opening(index - 1)
            return not (_WORD.fullmatch(text[opened - 1]) or text[opened - 1] in ")]")
        header = frame
        if frame.kind == "statement" and len(self.frames) > 1:
            header = self.frames[-2]
        if header.kind != "record" or before in (*_ATTRIBUTES, *_TYPE_OF, "noexcept"):
            return False
        head = text[frame.statement : index]
        if "operator" in head:
            return head[-1] != "operator"
        return "=" not in head and ":" not in head

    def _opening(self, index) -> int:
        depth = 0
        for at in range(index, -1, -1):
            depth += (self.text[at] == "]") - (self.text[at] == "[")
            if depth == 0:
                return at
        return 0

    def _in_angles(self, start, index) -> bool:
        return any(
            self.text[at] == "<" and (self.source.closing_angle(at) or 0) > index
            for at in range(start, index)
        )

    def _open(self, index):
        before, frame = self.text[index - 1], self.frames[-1]
        if index in self.enums:
            kind = "enum class" if self.enums[index] else "enum"
        elif index in self.records:
            members = _members(self.source, self.records[index], self.record_at)
            self.frames.append(_Frame("record", members, index + 1))
            return
        elif frame.kind == "values" or frame.kind == "initial value":
            # A lambda in an argument has a body.
            kind = "block" if before in (")", "mutable") else "initial value"
        else:
            kind = "block" if before in _BEFORE_BLOCKS else "initial value"
        self.frames.append(_Frame(kind, None, index + 1))

    def _close_brace(self, index):
        while len(self.frames) > 1 and self.frames[-1].kind == "statement":
            self.frames.pop()
        kind = self.frames[-1].kind
        if len(self.frames) > 1:
            self.frames.pop()
        if kind != "block":
            return
        if self.text[index + 1 : index + 2] != ["else"]:
            self._end_statement()
        self.frames[-1].statement = index + 1

    def _close(self, kinds):
        while len(self.frames) > 1 and self.frames[-1].kind == "statement":
            self.frames.pop()
        frame = self.frames[-1]
        if frame.kind not in kinds or len(self.frames) == 1:
            return
        if frame.names:
            # The parameters, and what a ``for`` declares, belong to the body or statement that follows.
            frame.kind = "statement"
        else:
            self.frames.pop()

    def _end_statement(self):
        while len(self.frames) > 1 and self.frames[-1].kind == "statement":
            self.frames.pop()


def _enum(source, index):
    """``(name index, index of the body, whether it is an enum class)`` of the enumeration at ``index``, or ``None``."""
    text, at, name = source.text, index + 1, None
    scoped = text[at] in ("class", "struct")
    at += scoped
    if _WORD.fullmatch(text[at]):
        name = at
        at += 1
    if text[at] == ":":
        while at < len(text) and (_WORD.fullmatch(text[at]) or text[at] in (":", "::")):
            at += 1
    return (name, at, scoped) if text[at : at + 1] == ["{"] else None


def _members(source, record, record_at) -> dict:
    """The names of the members of ``record``, with whether they are types."""
    text, names = source.text, {}
    index = start = record.opened + 1
    while index < record.closed:
        word = text[index]
        if word in _RECORDS and (inner := record_at(source, index)):
            names[text[inner.name]] = True
            index = inner.closed + 1
            continue
        if word == "enum" and (enum := _enum(source, index)):
            name, opened, scoped = enum
            closed = source.closing(opened) or record.closed
            if name is not None:
                names[text[name]] = True
            if not scoped:
                for at in range(opened + 1, closed):
                    if text[at - 1] in ("{", ",") and _WORD.fullmatch(text[at]):
                        names[text[at]] = False
            index = closed
            continue
        if word == "template":
            index = start = source.template_header(index)[1]
            continue
        if word in ("(", "[", "{"):
            closed = source.closing(index) or record.closed
            if word == "{" and text[index - 1] in _BEFORE_BLOCKS:
                start = closed
            index = closed
            continue
        if word == ";" or (
            word == ":" and text[index - 1] in ("public", "private", "protected")
        ):
            start = index + 1
        elif _WORD.fullmatch(word):
            is_type = _declares(source, start, index)
            if is_type is not None:
                names[word] = is_type
        index += 1
    return names


def _declares(source, start, index):
    """Whether the statement at ``start`` declares the name at ``index`` as a type, or ``None`` when it does not."""
    text = source.text
    if text[index + 1 : index + 2] and text[index + 1] not in _NOT_DECLARED:
        return None
    if text[index - 1] == "using":
        return True if text[index + 1] == "=" else None
    is_type = "typedef" in text[start:index]
    at = _behind_type(source, start, index)
    if at is None:
        return None
    if text[at] == "[":
        # ``auto [first, second] = pair;``
        return False if text[at - 1] in ("auto", "&", "&&") else None
    first = _behind_pointers(text, at, index)
    if first == index:
        return is_type
    before = index
    while text[before - 1] in _POINTERS:
        before -= 1
    if text[before - 1] != "," or not _WORD.fullmatch(text[first]):
        return None
    # A later variable of the declaration, unless a bracket or a template list is open.
    at = first
    while at < index:
        if text[at] in ("(", "[", "{"):
            at = source.closing(at) or index + 1
            continue
        if text[at] == "<" and (source.closing_angle(at) or 0) > index:
            if "=" not in text[at : source.closing_angle(at)]:
                return None
        at += 1
    return is_type if at == index else None


def _behind_type(source, at, index):
    """The index behind the type at ``at``, or ``None`` when the text up to ``index`` starts with no type."""
    text = source.text
    while at < index and (
        text[at] in _BEFORE_TYPES or text[at] in (*_ATTRIBUTES, *_RECORDS, "enum")
    ):
        attribute = text[at] in _ATTRIBUTES
        at += 1
        if attribute and text[at : at + 1] == ["("]:
            at = source.closing(at) or index
    if at < index and text[at] in _TYPE_OF:
        at = source.closing(at + 1) or index + 1
        while at + 1 < index and text[at] == "::":
            at += 2
        return at if at <= index else None
    if at >= index or not _WORD.fullmatch(text[at]) or text[at] in _NO_TYPES:
        return None
    if text[at] in _BUILTIN:
        while at < index and text[at] in _BUILTIN:
            at += 1
        return at
    at += 1
    while at < index:
        if text[at] == "::" and _WORD.fullmatch(text[at + 1]):
            at += 2
        elif text[at] == "<" and (closed := source.closing_angle(at)):
            at = closed
        else:
            break
    return at if at <= index else None


def _behind_pointers(text, at, index) -> int:
    while at < index and (
        text[at] in _POINTERS or (text[at] == "(" and text[at + 1] in _POINTERS)
    ):
        at += 1
    return at
