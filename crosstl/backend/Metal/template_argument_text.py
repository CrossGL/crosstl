"""Normalized spellings of Metal template arguments, memoized by their text.

The Metal importer compares template-ids by the normalized spelling of their arguments: comments and redundant
whitespace removed, and redundant parentheses dropped around an integral or Boolean literal. Template
materialization asks for the same few hundred spellings millions of times on a library of a few hundred kernels,
once for every specialization it compares a template-id with, so the spelling is computed once per distinct text.

The normalization is a pure function of the text, so a memo shared by every preprocessor returns exactly what a
fresh computation does. It is bounded and starts over once it holds :data:`TEMPLATE_ARGUMENT_TEXT_MEMO_LIMIT`
spellings.
"""

from __future__ import annotations

import math
import operator
import re
from typing import Callable

__all__ = [
    "TEMPLATE_ARGUMENT_TEXT_MEMO_LIMIT",
    "literal_template_arguments",
    "normalize_template_argument_text",
]

#: Distinct argument spellings the memo keeps before it starts over.
TEMPLATE_ARGUMENT_TEXT_MEMO_LIMIT = 1 << 16

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_SPACING_RE = re.compile(r"\s*([<>,:*&\[\](){}])\s*")
_LITERAL_RE = re.compile(
    r"(?:true|false|[-+]?(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+)[uUlL]*)"
)

_LITERAL_TOKEN = (
    r"(?:\b(?:true|false)\b|\b(?:0[xX][0-9A-Fa-f]+|0[bB][01]+|\d+)[uUlL]*\b(?!\.))"
)
_EXPRESSION_TOKEN = rf"(?:{_LITERAL_TOKEN}|\|\||&&|[=!<>]=|<<|>>|[-+*/%<>&|^~!?:()])"
_EXPRESSION_TOKEN_RE = re.compile(_EXPRESSION_TOKEN)
_LITERAL_EXPRESSION_RE = re.compile(rf"(?:\s*{_EXPRESSION_TOKEN})+\s*")

_memo: dict[str, str] = {}

# `int(4)` at the end of a template argument list, or in front of another number there.
_CONVERTED_LITERAL_RE = re.compile(
    r"(?<=[<,])(\s*)int\(\s*(\d{1,9})\s*\)(?=\s*(?:,\s*(?:int\(\s*)?\d+\s*\)?\s*)?>)"
)


def literal_template_arguments(code: str) -> str:
    """``code`` with ``matrix<float, int(2), int(3)>`` written ``matrix<float, 2, 3>``, as every later pass reads it."""
    if "int(" not in code:
        return code
    return _CONVERTED_LITERAL_RE.sub(r"\1\2", code)


def normalize_template_argument_text(
    value: str,
    strip_comments: Callable[[str], str],
    find_matching_delimiter: Callable[[str, int, str, str], int | None],
) -> str:
    """The normalized spelling of one template argument, with ``2+1`` spelled ``3``: both name one specialization.

    ``strip_comments`` removes comments outside string literals and ``find_matching_delimiter(text, start, opener,
    closer)`` returns the index of the delimiter that closes the one at ``start``. Both must be pure functions of
    their arguments, as the Metal preprocessor's scanners are.
    """
    try:
        return _memo[value]
    except KeyError:
        pass
    normalized = unfolded_template_argument_text(
        value, strip_comments, find_matching_delimiter
    )
    normalized = folded_literal_expression(normalized) or normalized
    if len(_memo) >= TEMPLATE_ARGUMENT_TEXT_MEMO_LIMIT:
        _memo.clear()
    _memo[value] = normalized
    return normalized


def unfolded_template_argument_text(
    value: str,
    strip_comments: Callable[[str], str],
    find_matching_delimiter: Callable[[str, int, str, str], int | None],
) -> str:
    """The normalized spelling of an argument that keeps the operators the source wrote."""
    value = strip_comments(value).strip()
    if not value:
        return ""
    collapsed = _WHITESPACE_RE.sub(" ", value)
    normalized = _PUNCTUATION_SPACING_RE.sub(r"\1", collapsed).strip()
    # Redundant parentheses around a literal non-type template argument do not change its value. Strip them only
    # after proving that the complete nested spelling reduces to an integral or Boolean literal. Grouping remains
    # semantic for expressions such as `(2 > 2)`: removing that pair would turn a recursive
    # `Struct<..., (2 > 2)>` substitution into the ambiguous token sequence `Struct<..., 2 > 2>`.
    candidate = normalized
    while candidate.startswith("(") and candidate.endswith(")"):
        closing = find_matching_delimiter(candidate, 0, "(", ")")
        if closing != len(candidate) - 1:
            break
        inner = candidate[1:-1].strip()
        if not inner:
            break
        candidate = inner
    if _LITERAL_RE.fullmatch(candidate):
        normalized = candidate
    return normalized


def folded_literal_expression(text: str) -> str | None:
    """The literal an integral or Boolean expression over literals has as its value, such as ``3`` for ``2+1``.

    ``None`` when ``text`` names anything, is a lone literal, or has no value every ``int`` holds exactly.
    """
    if _LITERAL_RE.fullmatch(text) or not _LITERAL_EXPRESSION_RE.fullmatch(text):
        return None
    tokens = _EXPRESSION_TOKEN_RE.findall(text)
    if not {"-", "~"}.isdisjoint(tokens) and any(
        token[-1] in "uUlL" and "u" in token.lower() for token in tokens
    ):
        return None  # Unsigned values wrap where these are negative.
    try:
        value, position = _conditional(tokens, 0)
    except (ArithmeticError, IndexError, ValueError):
        return None
    if position != len(tokens):
        return None
    return str(value).lower() if isinstance(value, bool) else str(value)


def _checked(value):
    if not isinstance(value, bool) and not -(2**31) <= value < 2**31:
        raise ArithmeticError("the value does not fit in an int")
    return value


def _quotient(left, right):
    return int(math.copysign(abs(left) // abs(right), left * right))


def _shifted(left, right, operation):
    if left < 0 or not 0 <= right < 32:
        raise ArithmeticError("the shift has no portable value")
    return operation(left, right)


_BINARY_OPERATIONS = (
    {"||": lambda a, b: bool(a) or bool(b)},
    {"&&": lambda a, b: bool(a) and bool(b)},
    {"|": lambda a, b: int(a) | int(b)},
    {"^": lambda a, b: int(a) ^ int(b)},
    {"&": lambda a, b: int(a) & int(b)},
    {"==": lambda a, b: a == b, "!=": lambda a, b: a != b},
    {
        "<": lambda a, b: a < b,
        ">": lambda a, b: a > b,
        "<=": lambda a, b: a <= b,
        ">=": lambda a, b: a >= b,
    },
    {
        "<<": lambda a, b: _shifted(a, b, operator.lshift),
        ">>": lambda a, b: _shifted(a, b, operator.rshift),
    },
    {"+": lambda a, b: a + b, "-": lambda a, b: a - b},
    {
        "*": lambda a, b: a * b,
        "/": _quotient,
        "%": lambda a, b: a - b * _quotient(a, b),
    },
)


def _conditional(tokens, position):
    value, position = _binary(tokens, position, 0)
    if position < len(tokens) and tokens[position] == "?":
        first, position = _conditional(tokens, position + 1)
        if tokens[position] != ":":
            raise ArithmeticError("a conditional expression without its second value")
        second, position = _conditional(tokens, position + 1)
        value = first if value else second
    return value, position


def _binary(tokens, position, level):
    if level == len(_BINARY_OPERATIONS):
        return _unary(tokens, position)
    operations = _BINARY_OPERATIONS[level]
    value, position = _binary(tokens, position, level + 1)
    while position < len(tokens) and tokens[position] in operations:
        operation = operations[tokens[position]]
        right, position = _binary(tokens, position + 1, level + 1)
        value = _checked(operation(value, right))
    return value, position


def _unary(tokens, position):
    token = tokens[position]
    if token == "(":
        value, position = _conditional(tokens, position + 1)
        if tokens[position] != ")":
            raise ArithmeticError("an open parenthesis")
        return value, position + 1
    if token in _UNARY_OPERATIONS:
        value, position = _unary(tokens, position + 1)
        return _checked(_UNARY_OPERATIONS[token](value)), position
    if token in ("true", "false"):
        return token == "true", position + 1
    digits = token.rstrip("uUlL")
    base = 8 if re.fullmatch(r"0[0-7]+", digits) else 0
    return _checked(int(digits, base)), position + 1


_UNARY_OPERATIONS = {
    "-": operator.neg,
    "+": operator.pos,
    "~": lambda value: ~int(value),
    "!": operator.not_,
}
