"""Structures that a CUDA or HIP program declares inside another one.

``struct Tree { struct Node { float key; int next; }; Node nodes[8]; };`` declares the type ``Tree::Node``. CrossGL
declares structures at program scope only. :func:`place_nested_records` runs before parsing and declares the inner
structure before the outer one, as ``Tree_Node``, and gives every use that name: ``Node`` in ``Tree`` and in what derives
from it, ``Tree::Node`` elsewhere. An inner structure of a class template is a template with the same parameters, since
each instance of the outer one has an inner one of its own ([temp.mem.class]p1). The types and constants of the
outer structure that the inner one names without qualification ([class.nest]p1) are replaced by what they stand for.
"""

from __future__ import annotations

import re

from .enum_declarations import split_enum_declarations
from .friend_functions import place_friend_functions
from .keyword_renames import (
    name_array_parameters,
    order_integer_words,
    order_memory_spaces,
    rename_crossgl_types,
    spell_complex_types,
    spell_typeof,
)
from .local_records import place_local_records
from .member_definitions import Tokens, place_member_definitions, split_list
from .record_declarations import split_record_declarations
from .statement_expressions import call_statement_expressions

__all__ = ["place_nested_records", "place_records"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_KEYWORDS = ("struct", "class", "union")
_LEVELS = 64
_STATIC = {"static", "constexpr", "const", "inline", "__device__", "__host__"}
_INTEGERS = {"int", "size_t", "unsigned", "unsigned int", "std :: size_t", "uint32_t"}


class _Record:
    """A structure with a body: the indices of its keyword, name and braces, and the names of its bases."""

    def __init__(self, keyword, name, opened, closed, bases):
        self.keyword, self.name = keyword, name
        self.opened, self.closed, self.bases = opened, closed, bases


def _record_at(source, index):
    """The structure whose keyword is at ``index``, or ``None`` for another use of the keyword or one without a name."""
    text = source.text
    if text[index] not in _KEYWORDS or (
        index and text[index - 1] in ("<", ",", "enum", "friend")
    ):
        return None
    at, name, bases = index + 1, None, []
    while at < len(text) and text[at] not in ("{", ";", ")", "=", ":", ">", "*", "&"):
        if text[at] in ("(", "["):
            at = source.closing(at)
        elif text[at] == "<":
            return None
        else:
            # ``__align__`` of ``struct __align__(16) Node {`` is an attribute, not the name.
            attribute = text[at + 1 : at + 2] == ["("]
            if (
                _WORD.fullmatch(text[at])
                and not attribute
                and text[at] not in ("final", "const")
            ):
                name = at
            at += 1
        if at is None:
            return None
    if at < len(text) and text[at] == ":":
        while at < len(text) and text[at] not in ("{", ";"):
            bases.append(text[at])
            at += 1
    if name is None or at >= len(text) or text[at] != "{":
        return None
    closed = source.closing(at)
    if closed is None:
        return None
    return _Record(index, name, at, closed - 1, bases)


def _records(source, start, end):
    """The structures with a body among the tokens from ``start`` to ``end``, without those inside them."""
    found, index = [], start
    while index < end:
        record = _record_at(source, index)
        if record is None:
            index += 1
            continue
        found.append(record)
        index = record.closed + 1
    return found


def _members(source, record):
    """The structures that the body of ``record`` declares, without those in its functions and templates."""
    text, index = source.text, record.opened + 1
    start = index
    while index < record.closed:
        item = text[index]
        if item in (";", ":"):
            index = start = index + 1
            continue
        inner = _record_at(source, index)
        if inner is not None:
            if "template" not in text[start:index]:
                yield inner
            index = start = inner.closed + 1
        elif item == "{":
            index = start = source.closing(index) or record.closed
        elif item in ("(", "["):
            index = source.closing(index) or record.closed
        else:
            index += 1


def _enumerators(source, opened, closed):
    """``{name: spelling}`` of the enumerators between the braces, as sums of the last given value and a count."""
    text, found, base, count = source.text, {}, "0", 0
    for first, last in split_list(text, opened + 1, closed):
        if text[first + 1 : first + 2] == ["="]:
            base, count = " ".join(text[first + 2 : last]), 0
        found[text[first]] = f"( ( {base} ) + {count} )" if count else f"( {base} )"
        count += 1
    return found


def _declared_name(words):
    """``(name, spelling)`` of the alias or static constant that ``words`` declare, or ``None``."""
    if words[:1] == ["using"] and words[2:3] == ["="]:
        return words[1], " ".join(words[3:])
    if words[:1] == ["typedef"] and not {"(", "["} & set(words):
        return words[-1], " ".join(words[1:-1])
    if "static" not in words or "=" not in words or "(" in words[: words.index("=")]:
        return None
    at = words.index("=")
    vtype = " ".join(word for word in words[: at - 1] if word not in _STATIC)
    value = " ".join(words[at + 1 :])
    if vtype in _INTEGERS:
        return words[at - 1], f"( {value} )"
    return words[at - 1], f"( ( {vtype} ) ( {value} ) )"


def _scope_names(source, record):
    """What the types and constants stand for that the body of ``record`` declares: ``{name: spelling}``.

    The names are its aliases, its enumerations without a scope and their enumerators, and its static constants.
    """
    text, names, index = source.text, {}, record.opened + 1
    start = index
    while index < record.closed:
        item = text[index]
        if item == "enum" and "{" in text[index : record.closed]:
            opened = text.index("{", index)
            head = text[index + 1 : opened]
            if ";" not in head and not {"class", "struct"} & set(head):
                closed = source.closing(opened) or record.closed
                names.update(_enumerators(source, opened, closed - 1))
                if head:
                    names[head[0]] = " ".join(head[2:]) or "int"
                index = closed
                continue
        if item in ("{", "(", "["):
            index = source.closing(index) or record.closed
            if item == "{" and text[index : index + 1] != [";"]:
                start = index
            continue
        if item == ";":
            declared = _declared_name(text[start:index])
            if declared is not None:
                names[declared[0]] = declared[1]
            start = index + 1
        index += 1
    return {name: text for name, text in names.items() if _WORD.fullmatch(name)}


def _declaration_start(source, tokens, index, value):
    """The index in ``tokens`` where the declaration of the structure whose keyword is at ``index`` starts."""
    at = source.at[index]
    while at > 0:
        previous = value(tokens[at - 1])
        if previous.strip() in (";", "{", "}") or previous.startswith("#"):
            break
        if not previous.strip() and "\n" in previous:
            # The HIP lexer gives a directive as the tokens of its line.
            line = at - 1
            while line > 0 and "\n" not in value(tokens[line - 1]):
                line -= 1
            if value(tokens[line]).startswith("#"):
                break
        at -= 1
    return at


def name_typedef_records(tokens, value, lexed):
    """``tokens`` with ``typedef struct { struct { int n; } size; } Grid;`` as ``struct Grid { struct { ... } size; };``.

    Only a structure with a name can have the ones that it declares moved in front of it.
    """
    source = Tokens(tokens, value)
    text, dropped, names = source.text, set(), {}
    for index in range(len(text) - 2):
        if text[index] != "typedef" or text[index + 1] not in _KEYWORDS:
            continue
        opened = index + 2
        while text[opened : opened + 1] == ["__attribute__"]:
            opened = source.closing(opened + 1) or len(text)
        closed = source.closing(opened) if text[opened : opened + 1] == ["{"] else None
        if (
            closed is None
            or text[closed + 1 : closed + 2] != [";"]
            or not _WORD.fullmatch(text[closed])
            or not any(word in _KEYWORDS for word in text[opened:closed])
        ):
            continue
        dropped |= {source.at[index], source.at[closed]}
        names[source.at[opened]] = lexed(text[closed])
    return [
        item
        for index, token in enumerate(tokens)
        if index not in dropped
        for item in (*names.get(index, ()), token)
    ]


def name_anonymous_records(tokens, value, lexed):
    """``tokens`` with a name for each structure without one that declares a member: ``struct { int n; } size;``.

    A structure without a name and without a member keeps its form, since its members belong to the outer structure.
    """
    source = Tokens(tokens, value)
    text, names = source.text, {}
    for record in _records(source, 0, len(text)):
        for index in range(record.opened + 1, record.closed):
            if text[index] not in _KEYWORDS or text[index - 1] in ("typedef", "enum"):
                continue
            at = index + 1
            while at < record.closed and text[at] != "{":
                at = source.closing(at) if text[at] in ("(", "[") else at + 1
                if at is None or text[at - 1] in (";", "=", ":"):
                    break
            if at is None or at >= record.closed or text[at] != "{":
                continue
            closed = source.closing(at)
            if (
                closed is None
                or _record_at(source, index) is not None
                or not _WORD.fullmatch(text[closed])
            ):
                continue
            name = f"{text[closed]}_type"
            while name in text:
                name += "_"
            names[source.at[at]] = lexed(name)
    if not names:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (*names.get(index, ()), token)
    ]


def place_nested_records(
    tokens, value, renamed_token, lexed, chosen=lambda text, name: True
):
    """``tokens`` with each structure inside another one declared before it.

    ``lexed(text)`` gives the tokens of a text.
    ``value(token)`` is the text of a token and ``renamed_token(token, text)`` a copy of it with another text.
    ``chosen(text, name)`` says whether the inner structure with the body ``text`` and that name is moved.
    """
    for _level in range(_LEVELS):
        source = Tokens(tokens, value)
        found = next(
            (
                (outer, inner)
                for outer in _records(source, 0, len(source.text))
                for inner in _members(source, outer)
                if chosen(
                    source.text[inner.opened + 1 : inner.closed],
                    source.text[inner.name],
                )
            ),
            None,
        )
        if found is None:
            break
        tokens = _place(source, tokens, value, renamed_token, lexed, *found)
    return tokens


def place_records(
    tokens,
    value,
    renamed_token,
    lexed,
    chosen=lambda text, name: True,
    *,
    plain=False,
    source_names=None,
):
    """Move member functions into their class and bring nested structures to file scope.

    Store the original class names in source_names so constructors can still refer to them.
    """

    def renamed_type(token, text):
        if source_names is not None:
            source_names[text] = value(token)
        return renamed_token(token, text)

    tokens = spell_typeof(tokens, value, renamed_token, lexed)
    tokens = call_statement_expressions(tokens, value, lexed)
    tokens = split_record_declarations(tokens, value, lexed, plain=plain)
    tokens = split_enum_declarations(tokens, value, lexed, members=plain)
    tokens = order_memory_spaces(order_integer_words(tokens, value), value)
    tokens = spell_complex_types(tokens, value, lexed)
    tokens = rename_crossgl_types(tokens, value, renamed_type)
    tokens = name_array_parameters(tokens, value, lexed)
    placed = place_member_definitions(tokens, value, renamed_token)
    placed = place_local_records(
        placed,
        value,
        renamed_type,
        _record_at,
        lambda source, tokens, index: _declaration_start(source, tokens, index, value),
    )
    moved = place_nested_records(placed, value, renamed_type, lexed, chosen)
    if moved is not placed:
        # The member functions of a structure that was inside another one: ``float Tree::Node::key() const { ... }``.
        moved = place_member_definitions(moved, value, renamed_token)

    def start_of(source, index):
        start = _declaration_start(source, moved, index, value)
        return next(at for at, item in enumerate(source.at) if item >= start)

    return place_friend_functions(
        moved,
        value,
        lexed,
        lambda source: _records(source, 0, len(source.text)),
        _scope_names,
        lambda name, names: _spelled_out(name, names, {}),
        start_of,
    )


def _place(source, tokens, value, renamed_token, lexed, outer, inner):
    text, at = source.text, source.at
    outer_name, name = text[outer.name], text[inner.name]
    placed = f"{outer_name}_{name}"
    while placed in text:
        placed += "_"
    start = _declaration_start(source, tokens, outer.keyword, value)
    first = next(index for index, item in enumerate(at) if item >= start)
    parameters, header_end = source.template_header(first)
    header = tokens[at[first] : at[header_end]] if parameters else []
    word = tokens[at[inner.name]]

    own = [renamed_token(word, placed)]
    use = list(own)
    if parameters:
        use += lexed(f"< {' , '.join(parameters)} >")
    hidden = {name, *_scope_names(source, inner)}
    scoped = {
        item: spelling
        for item, spelling in _scope_names(source, outer).items()
        if item not in hidden
    }
    derived = [
        item
        for item in _records(source, 0, len(text))
        if outer_name in item.bases
        and not parameters
        and name not in {text[member.name] for member in _members(source, item)}
    ]
    owners = {outer_name, *(text[item.name] for item in derived)}
    replaced = {}
    for index, item in enumerate(text):
        before = text[index - 1] if index else ""
        in_inner = inner.keyword <= index <= inner.closed
        if item == name and before not in (".", "->"):
            if before == "::":
                scope = _scope_start(text, index - 1, owners)
                if scope is not None:
                    given = tokens[at[scope] + 1 : at[index - 1]]
                    for position in range(scope, index):
                        replaced[position] = []
                    replaced[index] = [*own, *given]
            elif outer.opened < index < outer.closed or any(
                record.opened < index < record.closed for record in derived
            ):
                replaced[index] = own if in_inner else use
        elif in_inner and item in scoped and before not in (".", "->", "::"):
            replaced[index] = lexed(_spelled_out(item, scoped, {name: placed}))

    def spelled(begin, stop):
        """The tokens of ``text[begin:stop]`` with the names replaced."""
        result = []
        for index in range(begin, stop):
            following = at[index + 1] if index + 1 < len(at) else len(tokens)
            result += replaced.get(index, [tokens[at[index]]])
            result += tokens[at[index] + 1 : following]
        return result

    alone = text[inner.closed + 1] == ";"
    declaration = [*header, *spelled(inner.keyword, inner.closed + 1), *lexed(";")]
    return [
        *tokens[: at[0]],
        *spelled(0, first),
        *declaration,
        *spelled(first, inner.keyword),
        *([] if alone else use),
        *spelled(inner.closed + (2 if alone else 1), len(text)),
    ]


def _spelled_out(name, scoped, renamed):
    """What ``name`` stands for, without any name in ``scoped``."""
    text = scoped[name]
    for _level in range(len(scoped)):
        words = text.split()
        if scoped.keys().isdisjoint(words):
            break
        text = " ".join(scoped[word] if word in scoped else word for word in words)
    return " ".join(renamed[word] if word in renamed else word for word in text.split())


def _scope_start(text, index, owners):
    """The index of the name in ``owners`` that the ``::`` at ``index`` follows, with or without arguments."""
    at = index - 1
    if at >= 0 and set(text[at]) == {">"}:
        depth = 0
        while at >= 0:
            depth += len(text[at]) if set(text[at]) == {">"} else -(text[at] == "<")
            at -= 1
            if depth <= 0:
                break
    return at if at >= 0 and text[at] in owners else None
