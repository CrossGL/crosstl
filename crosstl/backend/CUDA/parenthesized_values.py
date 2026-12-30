"""Tells ``(N) - 1``, a difference, from ``(T) -1``, a cast, in CUDA and HIP programs ([expr.cast]).

The two have the same tokens. What decides is whether the name is one of a value or of a type.
"""

from __future__ import annotations

import re

__all__ = [
    "MAX_TOKENS",
    "declared_names",
    "ends_expression",
    "parenthesized_name",
]

# The tokens that ``(S<1, 2>::N) - 1`` may take up to the operator.
MAX_TOKENS = 40

_NAME = re.compile(r"[A-Za-z_]\w*")
_TYPE_WORDS = frozenset({"struct", "class", "union", "enum", "typename", "using"})
# Words before a name that do not make it a declared one.
_OTHER_WORDS = _TYPE_WORDS | {
    *(
        "return",
        "case",
        "goto",
        "else",
        "do",
        "new",
        "delete",
        "throw",
        "sizeof",
        "alignof",
        "operator",
    ),
    *(
        "namespace",
        "public",
        "private",
        "protected",
        "virtual",
        "template",
        "typedef",
        "friend",
    ),
}
_AFTER_NAME = frozenset({"=", ";", ",", "[", "(", "{", ")", ":", ">"})
# Between a value and what follows it, and before the operand of a cast.
_BOTH = frozenset({"*", "&", "+", "-", "(", "[", "++", "--"})
# What comes after an expression, but not before the operand of a cast.
_ENDS = frozenset(
    ") ] } , ; : ? . -> / % < > <= >= == != << >> | ^ && || = += -= *= /= %= &= |= ^= <<= >>=".split()
)


def ends_expression(text):
    """Whether the token ``text`` cannot start the operand of a cast."""
    return text in _ENDS


def declared_names(words):
    """The names that a program with the tokens ``words`` declares only for values, and those only for types."""
    values, types = set(), set()
    index, count = 0, len(words)
    while index < count:
        word = words[index]
        if word == "typedef":
            index = _typedef(words, index, types)
            continue
        if word == "enum":
            index = _enumeration(words, index, values, types)
            continue
        if _NAME.fullmatch(word) and index and index + 1 < count:
            before, after = words[index - 1], words[index + 1]
            if before in _TYPE_WORDS or (
                before == "..." and words[index - 2] in _TYPE_WORDS
            ):
                types.add(word)
            elif after in _AFTER_NAME and word not in _OTHER_WORDS:
                if before in ("*", "&", ">"):
                    named = after != "("
                elif before == "const":
                    named = after not in (")", ",", ">")
                else:
                    named = _NAME.fullmatch(before) and before not in _OTHER_WORDS
                if named:
                    values.add(word)
        index += 1
    return values - types, types - values


def _typedef(words, index, types):
    """The names of a ``typedef``; returns where the scan goes on: in the body of a structure, or after it."""
    start = index + 1
    while index < len(words) and words[index] not in (";", "{"):
        if words[index] not in ("(", "*") and words[min(index + 1, len(words) - 1)] in (
            *(";", ",", "[", ")"),
        ):
            types.add(words[index])
        index += 1
    if index < len(words) and words[index] == "{":
        end = _closing(words, index)
        while end < len(words) and words[end] != ";":
            types.add(words[end])
            end += 1
        return start
    return index


def _enumeration(words, index, values, types):
    start = index + 1
    while index < len(words) and words[index] not in ("{", ";", ")", ",", "="):
        index += 1
        if words[index - 1] in _TYPE_WORDS and index < len(words):
            types.add(words[index])
    if index >= len(words) or words[index] != "{":
        return start
    end, depth = _closing(words, index), 0
    for at in range(index, end):
        if words[at] in ("(", "{", "["):
            depth += 1
        elif words[at] in (")", "}", "]"):
            depth -= 1
        elif depth == 1 and words[at - 1] in ("{", ","):
            values.add(words[at])
    return end


def _closing(words, index):
    """The place after the bracket that closes the one at ``index``."""
    depth = 0
    while index < len(words):
        depth += (words[index] in ("(", "{", "[")) - (words[index] in (")", "}", "]"))
        index += 1
        if depth == 0:
            break
    return index


def parenthesized_name(words):
    """The ``N`` of ``words``, tokens that start with ``(N)``, ``(S::N)`` or ``(S<2>::N)`` and go on with a token that
    can come after a value and before the operand of a cast, or with ``(N[``, else ``None``.
    """
    name, depth = None, 0
    for index, word in enumerate(words):
        if index == 0:
            continue
        if depth == 0 and word == ")":
            after = words[index + 1] if index + 1 < len(words) else ""
            return name if after in _BOTH else None
        if depth == 0 and word == "[" and name is not None:
            # ``(N[1])`` is an element when ``N`` is a value.
            return name
        if word in ("<", ">", ">>"):
            depth += {"<": 1, ">": -1, ">>": -2}[word]
        elif depth and word in ("(", ")", ";", "{"):
            return None
        elif depth == 0 and _NAME.fullmatch(word):
            if name is not None and words[index - 1] != "::":
                return None
            name = word
        elif depth == 0 and word != "::":
            return None
    return None
