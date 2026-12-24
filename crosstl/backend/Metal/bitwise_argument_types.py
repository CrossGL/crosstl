"""Types of bitwise, comparison and logical call arguments in Metal sources.

``MetalPreprocessor._infer_argument_type`` typed ``n * 2`` but not ``n & 1``, so a call such as
``add_at<float>(data, row + ((corner & 2) >> 1), value)`` had an argument of unknown type and was not instantiated.

An expression is split at its last operator of lowest precedence, as C++ groups it ([expr.shift] to [expr.log.or]):

* ``a << b`` and ``a >> b`` have the promoted type of the left operand;
* ``a & b``, ``a ^ b`` and ``a | b`` follow the usual arithmetic conversions of integral operands;
* comparisons, ``&&`` and ``||`` are ``bool``.

A vector operand makes the result a vector of the same width, whose components a comparison turns into ``bool``
(MSL 4, section 3). ``~x`` has the promoted type of its operand and ``!x`` is ``bool``.

Operands are typed by the same inference. One without a built-in scalar or vector type, two vectors of different
types, and a ``<`` that may open a template argument list yield ``None``, and the call is handled as before.
"""

from __future__ import annotations

import re
from typing import Any, Callable

__all__ = ["infer_bitwise_type", "infer_complement_type"]

Infer = Callable[[str], "str | None"]

_PRECEDENCE = {
    "||": 0,
    "&&": 1,
    "|": 2,
    "^": 3,
    "&": 4,
    "==": 5,
    "!=": 5,
    "<": 6,
    ">": 6,
    "<=": 6,
    ">=": 6,
    "<<": 7,
    ">>": 7,
}
_TOKEN_RE = re.compile(
    r"->|<<=|>>=|\|\||&&|==|!=|<=|>=|<<|>>|[-+*/%&|^]=|[()\[\]{}<>|^&=?,;]"
)
_TEMPLATE_NAME_RE = re.compile(r"[A-Za-z_]\w*\s*$")
_AFTER_TEMPLATE_ID_RE = re.compile(r"\s*(?:\(|\{|::)")


def _split(preprocessor: Any, expr: str) -> tuple[str, str, str] | None:
    """``(left, operator, right)`` at the last operator of lowest precedence, or None without one."""

    depth = 0
    position = 0
    found: tuple[int, int, str] | None = None
    while True:
        match = _TOKEN_RE.search(expr, position)
        if match is None:
            break
        token = match.group(0)
        position = match.end()
        if token in "([{":
            depth += 1
            continue
        if token in ")]}":
            depth -= 1
            continue
        if depth or token == "->":
            continue
        if token not in _PRECEDENCE:
            return None
        before = expr[: match.start()].rstrip()
        if token == "<" and _TEMPLATE_NAME_RE.search(before):
            close = preprocessor._find_matching_angle(expr, match.start())
            if close is not None:
                if _AFTER_TEMPLATE_ID_RE.match(expr, close + 1) is None:
                    return None
                position = close + 1
                continue
        if not before or before[-1] in "+-*/%&|^<>=!~":
            # A unary `&` after another operator.
            continue
        if found is None or _PRECEDENCE[token] <= _PRECEDENCE[found[2]]:
            found = (match.start(), match.end(), token)
    if found is None:
        return None
    left, right = expr[: found[0]].strip(), expr[found[1] :].strip()
    return (left, found[2], right) if left and right else None


def _promoted(preprocessor: Any, base: str, width: int) -> str | None:
    if base not in preprocessor._METAL_INTEGRAL_SCALAR_TYPES:
        return None
    if width == 1:
        return preprocessor._promote_small_integral_scalar(base)
    return f"{base}{width}"


def _operand(preprocessor: Any, operand: str, infer: Infer) -> tuple[str, int] | None:
    inferred = infer(operand)
    if inferred is None or "*" in inferred:
        return None
    normalized = preprocessor._normalize_inferred_type(inferred)
    return preprocessor._scalar_and_width(normalized) if normalized else None


def infer_bitwise_type(preprocessor: Any, expr: str, infer: Infer) -> str | None:
    """The type of ``expr`` when a bitwise, comparison or logical operator joins it."""

    split = _split(preprocessor, expr)
    if split is None:
        return None
    left = _operand(preprocessor, split[0], infer)
    right = _operand(preprocessor, split[2], infer)
    if left is None or right is None:
        return None
    if left[1] != 1 and right[1] != 1 and left[1] != right[1]:
        return None
    width = max(left[1], right[1])
    precedence = _PRECEDENCE[split[1]]
    if precedence in {0, 1, 5, 6}:
        return "bool" if width == 1 else f"bool{width}"
    if right[0] not in preprocessor._METAL_INTEGRAL_SCALAR_TYPES:
        return None
    if precedence == 7:
        return None if left[1] < right[1] else _promoted(preprocessor, *left)
    if width == 1:
        return preprocessor._integral_arithmetic_operand_result_type(left[0], right[0])
    if left[1] == right[1]:
        return _promoted(preprocessor, *left) if left == right else None
    return _promoted(preprocessor, *(left if left[1] > 1 else right))


def infer_complement_type(preprocessor: Any, expr: str, infer: Infer) -> str | None:
    """The type of ``~x`` or ``!x``."""

    if expr[:1] not in {"~", "!"} or expr[:2] == "!=":
        return None
    operand = _operand(preprocessor, expr[1:].strip(), infer)
    if operand is None:
        return None
    if expr[0] == "~":
        return _promoted(preprocessor, *operand)
    return "bool" if operand[1] == 1 else f"bool{operand[1]}"
