"""Member functions that a CUDA or HIP program defines outside their class.

``float P::area() const { return w * h; }`` defines the function that ``struct P`` declares ([class.mfct]p1), and the
two forms mean the same. :func:`place_member_definitions` runs before parsing and puts the parameters, initializers and
body of each definition where the class declares the function, so that the parsers read one form. The default arguments
stay those of the declaration ([dcl.fct.default]p6), and the template parameters take the names that the class gives
them. A definition without a matching declaration stays where it is.
"""

from __future__ import annotations

import re

__all__ = ["Tokens", "is_for_device", "place_member_definitions", "split_list"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_CLOSING = {"(": ")", "[": "]", "{": "}"}


class Tokens:
    """The tokens with a text of a program, and the places where they match."""

    def __init__(self, tokens, value):
        self.tokens = tokens
        self.at = [index for index, item in enumerate(tokens) if value(item).strip()]
        self.text = [value(tokens[index]) for index in self.at]

    def closing(self, start):
        """The index after the bracket that closes the one at ``start``, or ``None``."""
        opened, closed = self.text[start], _CLOSING[self.text[start]]
        depth = 0
        for index in range(start, len(self.text)):
            depth += (self.text[index] == opened) - (self.text[index] == closed)
            if depth == 0:
                return index + 1
        return None

    def closing_angle(self, start):
        depth, index = 0, start
        while index is not None and index < len(self.text):
            text = self.text[index]
            if text in ("(", "["):
                index = self.closing(index)
                continue
            if text in ("{", "}", ";"):
                return None
            depth += (text == "<") - (len(text) if set(text) == {">"} else 0)
            index += 1
            if depth <= 0:
                return index
        return None

    def template_header(self, start):
        """``(names, index)`` after the header ``template <typename T, int N>`` at ``start``; no names without one."""
        if self.text[start : start + 2] != ["template", "<"]:
            return [], start
        end = self.closing_angle(start + 1)
        if end is None:
            return [], start
        parts = split_list(self.text, start + 2, end - 1)
        names = []
        for begin, stop in parts:
            words = self.text[begin:stop]
            words = words[: words.index("=")] if "=" in words else words
            names.append(words[-1] if words and _WORD.fullmatch(words[-1]) else "")
        return names, end


def split_list(text, start, end):
    """The ranges between the top-level commas of ``text[start:end]``."""
    parts, depth, begin = [], 0, start
    for index in range(start, end):
        item = text[index]
        if item in "([{<":
            depth += 1
        elif item in ")]}":
            depth -= 1
        elif item and set(item) == {">"}:
            depth -= len(item)
        elif item == "," and depth == 0:
            parts.append((begin, index))
            begin = index + 1
    return [*parts, (begin, end)] if begin < end else parts


def _parameter(text, start, end):
    """``(type, default)`` of a parameter: the texts of its type, and the index of its ``=`` or ``end``."""
    stop = next((i for i in range(start, end) if text[i] == "="), end)
    words = text[start:stop]
    name = next(
        (
            index
            for index in range(len(words) - 1, 0, -1)
            if _WORD.fullmatch(words[index])
        ),
        None,
    )
    if name is not None and (
        words[name + 1 : name + 2] in ([], ["["])
        and words[name - 1] not in ("::", "<", ",", "const", "struct", "unsigned")
        and not set(words[:name]) <= {"const", "volatile"}
        and not (words[name] in _BUILTIN)
    ):
        words = words[:name] + words[name + 1 :]
    return tuple(words), stop


_BUILTIN = frozenset(
    "void bool char short int long unsigned signed float double const volatile".split()
)


class _Class:
    def __init__(self, name, parameters, start, end):
        self.name, self.parameters = name, parameters
        self.start, self.end = start, end


def _classes(source):
    """The classes with a body at program or namespace scope."""
    found = {}
    text = source.text
    for index, item in enumerate(text):
        if item not in ("struct", "class") or (
            index and text[index - 1] in ("<", ",", "enum")
        ):
            continue
        at = index + 1
        while at < len(text) and text[at] not in ("{", ";", "(", ")", "=", ":", ">"):
            at = source.closing_angle(at) if text[at] == "<" else at + 1
            if at is None:
                break
        if at is None or at >= len(text) or text[at] not in ("{", ":"):
            continue
        names = [word for word in text[index + 1 : at] if _WORD.fullmatch(word)]
        if not names or "<" in text[index + 1 : at]:
            continue
        name = names[-2] if names[-1] == "final" and len(names) > 1 else names[-1]
        while at < len(text) and text[at] not in ("{", ";"):
            at += 1
        if at >= len(text) or text[at] != "{":
            continue
        end = source.closing(at)
        if end is None:
            continue
        found[name] = _Class(name, _header_before(source, index), at + 1, end - 1)
    return found


def _header_before(source, index):
    """The names of the template parameters of the class whose keyword is at ``index``."""
    at = index - 1
    while at >= 0 and source.text[at] not in (";", "}", "{", "template"):
        at -= 1
    if at < 0 or source.text[at] != "template":
        return []
    names, end = source.template_header(at)
    return names if end == index else []


def _definitions(source, classes):
    """``(start, class, names, member, parenthesis)`` of each function defined through the name of its class."""
    text = source.text
    index, start = 0, 0
    inside = sorted((item.start, item.end) for item in classes.values())
    while index < len(text):
        item = text[index]
        body = next((end for begin, end in inside if begin == index), None)
        if body is not None:
            index = body
            continue
        if item in (";", "}") or (item == "{" and _is_scope(text, start, index)):
            index = start = index + 1
            continue
        if item == "{":
            index = source.closing(index) or len(text)
            start = index
            continue
        if item in ("(", "["):
            index = source.closing(index) or len(text)
            continue
        if item == "=":
            while index < len(text) and text[index] != ";":
                index = (
                    source.closing(index) or len(text)
                    if text[index] in _CLOSING
                    else index + 1
                )
            continue
        if item not in classes:
            index += 1
            continue
        names, at = [], index + 1
        if text[at : at + 1] == ["<"]:
            end = source.closing_angle(at)
            if end is None:
                index += 1
                continue
            names = ["".join(text[a:b]) for a, b in split_list(text, at + 1, end - 1)]
            at = end
        if text[at : at + 1] != ["::"]:
            index += 1
            continue
        member, at = _member_name(text, at + 1)
        if member is None or text[at : at + 1] != ["("]:
            index += 1
            continue
        closed = source.closing(at)
        if closed is None:
            return
        body = closed
        while body < len(text) and text[body] not in ("{", ";", "="):
            if text[body] == "(":
                body = source.closing(body) or len(text)
            elif (
                text[body + 1 : body + 2] == ["{"]
                and _WORD.fullmatch(text[body])
                and ":" in text[closed:body]
            ):
                # A member initializer in braces, ``: v{x}``.
                body = source.closing(body + 1) or len(text)
            else:
                body += 1
        if body >= len(text) or text[body] != "{":
            index = body
            continue
        end = source.closing(body)
        if end is None:
            return
        yield start, classes[item], names, member, at, closed, end
        index = start = end


def _is_scope(text, start, index):
    return text[start : start + 1] == ["namespace"] or text[start:index] == [
        "extern",
        '"C"',
    ]


def _member_name(text, at):
    """``("operator+=", index)`` after the name of a member function at ``at``; no name for a destructor."""
    if text[at : at + 1] == ["operator"]:
        end = at + 1
        if text[end : end + 1] in (["("], ["["]):
            return "operator" + "".join(text[end : end + 2]), end + 2
        while end < len(text) and text[end] != "(":
            end += 1
        return "operator" + "".join(text[at + 1 : end]), end
    if at < len(text) and _WORD.fullmatch(text[at]):
        return text[at], at + 1
    return None, at


def _signature(text, start, end, renamed):
    signature = []
    for begin, stop in split_list(text, start, end):
        words, _stop = _parameter(text, begin, stop)
        signature.append(
            tuple(renamed[word] if word in renamed else word for word in words)
        )
    return [] if signature == [("void",)] else signature


def is_for_device(specifiers):
    """Whether a function declared with ``specifiers`` can run on the device; one of the host stays where it is."""
    return any(
        "device" in word.lower() or word in ("constexpr", "consteval")
        for word in specifiers
    )


def _declaration(source, owner, member, signature, renamed_is_const):
    """The parameter list and the end of the declaration of ``member`` in ``owner``: ``(open, close, semicolon)``."""
    text = source.text
    index, found = owner.start, []
    while index < owner.end:
        item = text[index]
        if item == "{":
            index = source.closing(index) or owner.end
            continue
        name, at = (
            _member_name(text, index)
            if item == "operator" or _WORD.fullmatch(item)
            else (None, index)
        )
        if name != member or text[at : at + 1] != ["("]:
            index = (source.closing(index) or owner.end) if item == "(" else index + 1
            continue
        closed = source.closing(at) or owner.end
        end = closed
        while end < owner.end and text[end] not in ("{", ";", "=", ":"):
            end = (source.closing(end) or owner.end) if text[end] == "(" else end + 1
        if (
            end < owner.end
            and text[end] == ";"
            and _signature(text, at + 1, closed - 1, {}) == signature
            and ("const" in text[closed:end]) == renamed_is_const
        ):
            found.append((at, closed, end))
        index = max(end, closed)
    return found[0] if len(found) == 1 else None


def place_member_definitions(tokens, value, renamed_token):
    """``tokens`` with each member function defined outside its class defined where the class declares it.

    ``value(token)`` is the text of a token and ``renamed_token(token, text)`` a copy of it with another text.
    """
    if not any(value(token) == "::" for token in tokens):
        return tokens
    source = Tokens(tokens, value)
    classes = _classes(source)
    if not classes:
        return tokens
    text, at = source.text, source.at
    removed, replaced = [], {}
    for start, owner, names, member, opened, closed, end in _definitions(
        source, classes
    ):
        if len(names) != len(owner.parameters) or "" in names:
            continue
        renamed = {
            given: name for given, name in zip(names, owner.parameters) if given != name
        }
        if renamed and set(renamed.values()) & set(text[start:end]):
            continue
        body = closed
        while text[body] not in ("{", ":"):
            body += 1
        declared = _declaration(
            source,
            owner,
            member,
            _signature(text, opened + 1, closed - 1, renamed),
            "const" in text[closed:body],
        )
        if declared is None or declared[2] in replaced:
            continue
        first = declared[0]
        while first > owner.start and text[first - 1] not in (";", "{", "}"):
            first -= 1
        if not is_for_device(text[start:opened] + text[first : declared[0]]):
            continue

        def moved(first, last, renamed=renamed):
            return [
                (
                    renamed_token(token, renamed[value(token)])
                    if value(token) in renamed
                    else token
                )
                for token in tokens[at[first] : at[last - 1] + 1]
            ]

        parameters = []
        own = split_list(text, opened + 1, closed - 1)
        for (begin, stop), (first, last) in zip(
            own, split_list(text, declared[0] + 1, declared[1] - 1)
        ):
            if parameters:
                parameters.append(tokens[at[begin - 1]])
            parameters += moved(begin, stop)
            _words, default = _parameter(text, first, last)
            parameters += tokens[at[default] : at[last]] if default < last else []
        replaced[declared[2]] = (
            declared[0] + 1,
            declared[1] - 1,
            parameters,
            moved(body, end),
        )
        removed.append((at[start], at[end - 1] + 1))
    if not removed:
        return tokens
    result, position = [], 0
    edits = [(first, last, []) for first, last in removed]
    for semicolon, (first, last, parameters, body) in replaced.items():
        edits.append((at[first], at[last], parameters))
        edits.append((at[semicolon], at[semicolon] + 1, body))
    for first, last, items in sorted(edits, key=lambda edit: edit[:2]):
        result += [*tokens[position:first], *items]
        position = last
    return [*result, *tokens[position:]]
