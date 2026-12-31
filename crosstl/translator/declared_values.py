"""Tell a comparison from a template: whether the name in front of a ``<`` is a value that the program declares.

``f(a < b, c > (d))`` passes two comparisons where ``a`` is a variable, and the result of the template function ``a``
where it is one. DXC and slangc look the name up. The parsers of HLSL, Slang and CrossGL read tokens before anything is
declared, so the declaration is looked for in the tokens. A token is a tuple of its kind and its text.
"""

from __future__ import annotations

import re

__all__ = ["names_a_value"]

_WORD = re.compile(r"[A-Za-z_]\w*\Z")
_SWIZZLE = re.compile(r"(?:[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}|(?:_m?[0-4]{2}){1,4})\Z")
# Words that a statement or an expression begins with, so the name that follows is not declared there.
_NO_TYPES = frozenset(
    """associatedtype case class defer delete discard do else enum extension goto import in interface module namespace
    new return sizeof struct throw typealias typedef typename union using where""".split()
)
_AFTER_DECLARED = frozenset({"=", ";", ",", ")", "[", ":"})
_OPENS = {")": "(", "]": "[", "}": "{"}


def names_a_value(tokens, index):
    """Whether the name at ``index`` is a variable, a parameter, a data member or a swizzle of the program.

    A name with no declaration in ``tokens`` is no value: it may be a template of the language or of its library.
    """
    if index < 0 or not _is_word(tokens[index][1]):
        return False
    name = tokens[index][1]
    places = (place for place, token in enumerate(tokens) if token[1] == name)
    if index and (
        tokens[index - 1][1] in {".", "::"}
        or [token[1] for token in tokens[max(index - 2, 0) : index]] == [":", ":"]
    ):
        return _SWIZZLE.match(name) is not None or any(
            _declares(tokens, place) or _enumerates(tokens, place) for place in places
        )
    position = index - 1
    while position >= 0:
        text = tokens[position][1]
        if text == "}":
            position = _scope_start(tokens, position)
        elif text == name and _declares(tokens, position):
            return True
        position -= 1
    # Only a name still unresolved here needs a search for unscoped enumerators.
    return any(_enumerates(tokens, place, unscoped=True) for place in places)


def _is_word(text):
    return isinstance(text, str) and _WORD.match(text) is not None


def _opening(tokens, position):
    """The index of the bracket that the closing one at ``position`` belongs to, or 0."""
    closing, depth = tokens[position][1], 0
    opening = _OPENS[closing]
    while position > 0:
        text = tokens[position][1]
        depth += (text == closing) - (text == opening)
        if not depth:
            break
        position -= 1
    return position


def _scope_start(tokens, position):
    """The index where the block that closes at ``position`` begins, with the parameters or the head of its loop."""
    position = _opening(tokens, position)
    head = position - 1
    while head > 0 and (tokens[head][1] == ":" or _is_word(tokens[head][1])):
        head -= 1  # ``) : SV_Target {``
    return _opening(tokens, head) if tokens[head][1] == ")" else position


def _declares(tokens, position):
    """Whether the name at ``position`` is declared there as a value."""
    if (
        not position
        or position + 1 >= len(tokens)
        or tokens[position + 1][1] not in _AFTER_DECLARED
    ):
        return False
    before = tokens[position - 1][1]
    if before in {"(", ","} and tokens[position + 1][1] == ":":
        return True  # ``func f(a : int)``
    if before != ",":
        return _ends_type(tokens, position - 1) and not _in_typedef(tokens, position)
    # ``int a = f(x, y), b = 2;``: the first name of the list follows the type.
    comma = position - 1
    position = comma
    while position >= 0 and tokens[position][1] not in {";", "{", "}", "(", "["}:
        if tokens[position][1] in _OPENS:
            position = _opening(tokens, position)
        position -= 1
    start = position + 1
    while tokens[start][1] in {"const", "static", "precise", "uniform", "var", "let"}:
        if tokens[start][1] in {"var", "let"}:
            return True
        start += 1
    if not _is_word(tokens[start][1]) or tokens[start][1] in _NO_TYPES:
        return False
    if tokens[start + 1][1] == "<":
        # The type has to end before this comma. In ``if (a < b, flag)``
        # the less-than sign starts no template, and a closing angle need not exist.
        while start + 1 < comma and tokens[start + 1][1] not in {">", ">>"}:
            start += 1
        if start + 1 == comma:
            return False
        start += 1
    return _is_word(tokens[start + 1][1])


def _enumerates(tokens, position, unscoped=False):
    """Whether the name at ``position`` is an enumerator; ``unscoped`` when it needs no ``E.`` in front of it."""
    if (
        not position
        or position + 1 >= len(tokens)
        or tokens[position - 1][1] not in {"{", ","}
        or tokens[position + 1][1] not in {"=", ",", "}"}
    ):
        return False
    start = position - 1
    while start >= 0 and tokens[start][1] not in {"{", ";", "("}:
        start = _opening(tokens, start) if tokens[start][1] in _OPENS else start
        start -= 1
    if start < 0 or tokens[start][1] != "{":
        return False
    head = start - 1
    while head >= 0 and tokens[head][1] not in {"enum", "{", "}", ";", "(", ")"}:
        head -= 1
    if head < 0 or tokens[head][1] != "enum":
        return False
    return (
        not unscoped
        or tokens[head + 1][1] in {"{", ":"}
        or any(token[1] == "UnscopedEnum" for token in tokens[max(head - 4, 0) : head])
    )


def _in_typedef(tokens, position):
    """Whether the statement of the name at ``position`` declares a type, ``typedef float3 V;``."""
    while position > 0 and tokens[position - 1][1] not in {";", "{", "}"}:
        position -= 1
    return tokens[position][1] == "typedef"


def _ends_type(tokens, position):
    """Whether the token at ``position``, in front of a name, ends the type of a declaration."""
    if tokens[position][1] in {"*", "&"}:
        position -= 1
    if tokens[position][1] == "]":
        position = _opening(tokens, position) - 1
    depth = 0
    if tokens[position][1] in {">", ">>"}:
        while position > 0 and tokens[position][1] not in {";", "{", "}", "="}:
            depth += {">": 1, ">>": 2, "<": -1}.get(tokens[position][1], 0)
            position -= 1
            if depth <= 0:
                break
    text = tokens[position][1]
    return depth <= 0 and _is_word(text) and text not in _NO_TYPES
