"""Parse the C-family integral literals and constant expressions of attributes and project metadata."""

from __future__ import annotations

import re

_INTEGER_SUFFIX = r"(?:[uU](?:[lL]{1,2})?|[lL]{1,2}[uU]?)"
_INTEGER_LITERAL = re.compile(
    r"^(?P<body>"
    r"0[xX][0-9A-Fa-f](?:'?[0-9A-Fa-f])*|"
    r"0[bB][01](?:'?[01])*|"
    r"0(?:'?[0-7])*|"
    r"[1-9](?:'?[0-9])*"
    rf")(?P<suffix>{_INTEGER_SUFFIX})?$"
)


class CFamilyIntegralLiteralError(ValueError):
    """A value is not a supported C-family integral literal."""

    def __init__(self, spelling: str, reason: str) -> None:
        self.spelling = spelling
        self.reason = reason
        super().__init__(f"invalid C-family integral literal {spelling!r}: {reason}")


def _invalid_literal_reason(spelling: str) -> str:
    if not spelling:
        return "missing"
    if spelling.startswith("-"):
        return "negative"
    if spelling.startswith("+") or re.search(r"\s", spelling):
        return "unsupported-expression"
    if "''" in spelling or spelling.startswith("'") or spelling.endswith("'"):
        return "invalid-digit-separator"

    lowered = spelling.lower()
    if lowered.startswith("0x"):
        body = re.match(r"0[xX]([0-9A-Za-z']*)", spelling)
        digits = body.group(1) if body is not None else ""
        if not digits or any(
            character not in "0123456789abcdefABCDEF'" for character in digits
        ):
            return "invalid-digit"
    elif lowered.startswith("0b"):
        body = re.match(r"0[bB]([0-9A-Za-z']*)", spelling)
        digits = body.group(1) if body is not None else ""
        if not digits or any(character not in "01'" for character in digits):
            return "invalid-digit"
    elif re.match(r"^0[0-9']", spelling) and any(
        character in "89" for character in spelling
    ):
        return "invalid-octal-digit"

    if re.match(r"^[0-9]", spelling) and re.search(r"[A-Za-z_]", spelling):
        return "invalid-suffix"
    if re.search(r"[()+\-*/%<>&|^~?:,]", spelling):
        return "unsupported-expression"
    return "invalid-literal"


def parse_c_family_integral_literal(spelling: str) -> int:
    """Return the numeric value of one non-negative C-family integer literal."""

    if not isinstance(spelling, str):
        raise TypeError("C-family integral literal spelling must be a string")
    text = spelling.strip()
    match = _INTEGER_LITERAL.fullmatch(text)
    if match is None:
        raise CFamilyIntegralLiteralError(text, _invalid_literal_reason(text))

    body = match.group("body").replace("'", "")
    if body.lower().startswith("0x"):
        return int(body[2:], 16)
    if body.lower().startswith("0b"):
        return int(body[2:], 2)
    if len(body) > 1 and body.startswith("0"):
        return int(body, 8)
    return int(body, 10)


_EXPRESSION_TOKEN = re.compile(
    r"\s*(?:(?P<literal>[0-9][0-9A-Za-z_']*)|(?P<operator><<|>>|[-+*/%&|^~()]))"
)
# C's binary operators from the loosest to the tightest, each level left-associative.
_BINARY_LEVELS = (("|",), ("^",), ("&",), ("<<", ">>"), ("+", "-"), ("*", "/", "%"))
_MAXIMUM_SHIFT = 63


def parse_c_family_integral_expression(spelling: str) -> int:
    """Return the value of integer literals joined by C's arithmetic and bitwise operators and parentheses.

    A name is not resolved: ``unsupported-expression`` is the reason for it, as for a division by zero or a shift by
    a negative or too large number. The value may be negative.
    """
    if not isinstance(spelling, str):
        raise TypeError("C-family integral expression spelling must be a string")
    text = spelling.strip()
    if not re.search(r"[-+*/%&|^~()<>]", text):
        return parse_c_family_integral_literal(text)
    unsupported = CFamilyIntegralLiteralError(text, "unsupported-expression")
    tokens: list[int | str] = []
    position = 0
    while position < len(text):
        match = _EXPRESSION_TOKEN.match(text, position)
        if match is None:
            raise unsupported
        literal = match.group("literal")
        tokens.append(
            match.group("operator")
            if literal is None
            else parse_c_family_integral_literal(literal)
        )
        position = match.end()
    tokens.reverse()  # The next token is the last one.

    def operand() -> int:
        token = tokens.pop() if tokens else None
        if token == "(":
            value = binary(0)
            if not tokens or tokens.pop() != ")":
                raise unsupported
            return value
        if token in ("+", "-", "~"):
            value = operand()
            return {"+": value, "-": -value, "~": ~value}[token]
        if not isinstance(token, int):
            raise unsupported
        return token

    def binary(level: int) -> int:
        if level == len(_BINARY_LEVELS):
            return operand()
        left = binary(level + 1)
        while tokens and tokens[-1] in _BINARY_LEVELS[level]:
            operator = tokens.pop()
            value = _apply(operator, left, binary(level + 1))
            if value is None:
                raise unsupported
            left = value
        return left

    result = binary(0)
    if tokens:
        raise unsupported
    return result


def _apply(operator: str, left: int, right: int) -> int | None:
    """The value of a binary operator as C computes it, or ``None`` where C leaves it undefined."""
    if operator in ("/", "%"):
        if right == 0:
            return None
        quotient = abs(left) // abs(right)
        quotient = quotient if (left < 0) == (right < 0) else -quotient
        return quotient if operator == "/" else left - quotient * right
    if operator in ("<<", ">>"):
        if not 0 <= right <= _MAXIMUM_SHIFT:
            return None
        return left << right if operator == "<<" else left >> right
    return {
        "+": left + right,
        "-": left - right,
        "*": left * right,
        "&": left & right,
        "^": left ^ right,
        "|": left | right,
    }[operator]
