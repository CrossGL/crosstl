"""What a reference accessor returns: ``if (i == 0) return x; return y;`` returns ``(i == 0 ? x : y)``.

A method such as ``thread float& at(int i) thread`` is written as the object that it returns, in place of its call. An
accessor of named members has a ``return`` for each of them, in branches or in the cases of a ``switch``.
:func:`returned_choice` makes one expression of these, and the passes that write to the object a conditional chooses
(:mod:`crosstl.translator.semantics.conditional_places`) do the rest. A body that does anything besides choosing and
returning has no such form.
"""

from __future__ import annotations

import re

__all__ = [
    "Choice",
    "is_repeatable",
    "pointed_element",
    "returned_choice",
    "storage_steps",
]

_KEYWORD = re.compile(r"(return|if|else|switch|case|default)\b")
_LABEL = re.compile(r"\s*(?:case\b(?P<value>[^:?]+)|default\s*):(?!:)")
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_CONVERSION = re.compile(
    r"(?:bool|u?(?:char|short|int|long)|half|float)[234]?|(?:u?int(?:8|16|32|64)|s?size|ptrdiff)_t"
)
_ARITHMETIC = frozenset("abs ceil clamp floor fmod max min round sign trunc".split())
# Assignments, steps, literals of text and lambdas. ``==``, ``<=``, ``>=`` and ``!=`` compare.
_EFFECT = re.compile(r"\+\+|--|(?<![=!<>])=(?!=)|<<=|>>=|[;{}\"\\]|\[\s*[&=\]]")
_POINTED = re.compile(
    r"\*\s*(?:(?P<only>self\s*\.\s*\w+)|\(\s*(?P<data>self\s*\.\s*\w+)\s*\+\s*(?P<index>[^;,]+)\))"
)
_LEFT_OUT = 512


class Choice:
    """``condition ? first : second``, where each side is a text or another choice."""

    def __init__(self, condition, first, second):
        self.condition = condition
        self.first = first
        self.second = second

    def leaves(self):
        for side in (self.first, self.second):
            if isinstance(side, Choice):
                yield from side.leaves()
            else:
                yield side

    def conditions(self):
        yield self.condition
        for side in (self.first, self.second):
            if isinstance(side, Choice):
                yield from side.conditions()

    def apply(self, change):
        """The choice between what ``change`` makes of the texts."""
        first, second = (
            side.apply(change) if isinstance(side, Choice) else change(side)
            for side in (self.first, self.second)
        )
        return Choice(self.condition, first, second)

    def __str__(self):
        return f"(({self.condition}) ? {self.first} : {self.second})"


def is_repeatable(expression):
    """Whether evaluating ``expression`` again, or not at all, changes nothing."""
    text = expression.strip()
    return (
        bool(text)
        and _EFFECT.search(text) is None
        and all(
            _CONVERSION.fullmatch(name)
            or name in _ARITHMETIC
            or name in ("static_cast", "as_type")
            for name in _CALL.findall(text)
        )
    )


def pointed_element(expression):
    """``self.data[i]`` for ``*(self.data + i)`` and ``self.data[0]`` for ``*self.data``."""
    match = _POINTED.fullmatch(expression)
    if match is None:
        return expression
    index = match["index"]
    if index is not None and re.search(r"[?:<>=!&|^]|\)[^()]*\(", index):
        # Operators that bind less than ``+``, or parentheses that do not enclose one index.
        return expression
    return f"{match['data'] or match['only']}[{index or 0}]"


def storage_steps(expression, find_close):
    """``(member, steps)`` of ``self.member[i].other``: each step is an index or ``None`` for a member; or ``None``."""
    match = re.match(r"self\s*\.\s*([A-Za-z_]\w*)\s*", expression)
    if match is None:
        return None
    steps, position = [], match.end()
    while position < len(expression):
        if expression[position] == "[":
            close = find_close(expression, position, "[", "]")
            if close is None:
                return None
            steps.append(expression[position + 1 : close])
            position = close + 1
        elif found := re.compile(r"\.\s*[A-Za-z_]\w*").match(expression, position):
            steps.append(None)
            position = found.end()
        else:
            return None
        while position < len(expression) and expression[position].isspace():
            position += 1
    return match.group(1), steps


def returned_choice(body, find_close):
    """The text or the :class:`Choice` that the statements ``body`` return, or ``None``.

    ``find_close(text, position, opening, closing)`` gives the position of the matching delimiter.
    """
    return _Reader(find_close).returned(body, 0)


class _Reader:
    def __init__(self, find_close):
        self.find_close = find_close
        self.left = _LEFT_OUT

    def returned(self, text, depth):
        """What the statements ``text`` return when they run."""
        text = text.strip()
        self.left -= 1
        if not text or depth > 32 or self.left < 0:
            return None
        if text[0] == ";":
            return self.returned(text[1:], depth + 1)
        if text[0] == "{":
            close = self.find_close(text, 0, "{", "}")
            if close is None:
                return None
            return self.returned(text[1:close] + "\n" + text[close + 1 :], depth + 1)
        keyword = _KEYWORD.match(text)
        if keyword is None:
            return None
        rest = text[keyword.end() :]
        if keyword.group(1) == "return":
            value, found, _after = rest.partition(";")
            return self._value(value, depth) if found else None
        if keyword.group(1) == "if":
            return self._branches(rest, depth)
        if keyword.group(1) == "switch":
            return self._cases(rest, depth)
        return None

    def _value(self, text, depth):
        """What ``return text;`` returns, with ``c ? x : y`` as a choice."""
        text = text.strip()
        while (
            text.startswith("(") and self.find_close(text, 0, "(", ")") == len(text) - 1
        ):
            text = text[1:-1].strip()
        marks, nested, inside = [], 0, 0
        for match in re.finditer(r"::|[?:(\[{)\]}]", text):
            mark = match.group()
            inside += (mark in "([{") - (mark in ")]}")
            if inside or mark not in "?:":
                continue
            if mark == "?" and marks:
                nested += 1
            elif mark == ":" and nested:
                nested -= 1
            elif len(marks) < 2:
                marks.append(match.start())
        if len(marks) < 2:
            return text or None
        condition = text[: marks[0]].strip()
        first = self._value(text[marks[0] + 1 : marks[1]], depth + 1)
        second = self._value(text[marks[1] + 1 :], depth + 1)
        self.left -= 1
        if (
            depth > 32
            or self.left < 0
            or not is_repeatable(condition)
            or not first
            or not second
        ):
            return None
        return Choice(condition, first, second)

    def _condition(self, text):
        """``(condition, rest)`` of a text that starts with a condition in parentheses."""
        text = text.lstrip()
        close = self.find_close(text, 0, "(", ")") if text.startswith("(") else None
        if close is None or not is_repeatable(text[1:close]):
            return None, ""
        return text[1:close].strip(), text[close + 1 :].strip()

    def _statement(self, text):
        """``(first, rest)`` of a text of statements."""
        text = text.strip()
        if text.startswith("{"):
            close = self.find_close(text, 0, "{", "}")
        elif text.startswith("return"):
            close = text.find(";")
            close = None if close < 0 else close
        else:
            close = None
        return (None, "") if close is None else (text[: close + 1], text[close + 1 :])

    def _branches(self, text, depth):
        condition, rest = self._condition(text)
        if condition is None:
            return None
        taken, rest = self._statement(rest)
        if taken is None:
            return None
        otherwise = re.sub(r"^\s*else\b", "", rest)
        follows = rest
        if otherwise != rest:
            # What follows ``else`` returns by itself, or the statements after it do.
            follows = ""
            if not re.match(r"\s*if\b", otherwise):
                other, follows = self._statement(otherwise)
                if other is None:
                    return None
                otherwise = other + "\n" + follows
        first = self.returned(taken + "\n" + follows, depth + 1)
        second = self.returned(otherwise, depth + 1)
        if first is None or second is None:
            return None
        return Choice(condition, first, second)

    def _cases(self, text, depth):
        value, rest = self._condition(text)
        if value is None or not rest.startswith("{"):
            return None
        close = self.find_close(rest, 0, "{", "}")
        if close is None:
            return None
        cases, after = rest[1:close], rest[close + 1 :]
        chosen, default, labels = [], None, []
        while cases.strip():
            label = _LABEL.match(cases)
            if label is not None:
                labels.append(label.group("value"))
                cases = cases[label.end() :]
                continue
            statement, cases = self._statement(cases)
            found = statement and self.returned(statement, depth + 1)
            if not found or not labels:
                return None
            if None in labels:
                default = found
            chosen += [(label, found) for label in labels if label is not None]
            labels = []
        result = default if default is not None else self.returned(after, depth + 1)
        if labels or result is None:
            return None
        for label, found in reversed(chosen):
            result = Choice(f"({value}) == {label.strip()}", found, result)
        return result
