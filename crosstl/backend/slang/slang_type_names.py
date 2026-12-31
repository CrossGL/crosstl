"""Slang type spellings as the parser keeps them: splitting, substitution and matching.

The parser stores a type as text, such as ``Pair<int, float3>[2]``. :mod:`.slang_object_import` makes generic
structures and functions concrete, which takes those texts apart.
"""

from __future__ import annotations

import ast
import operator
import re

__all__ = [
    "array_element",
    "array_length",
    "evaluated",
    "literal_type",
    "sized_vector_names",
    "split_generic",
    "strip_array",
    "substitute",
    "type_identifier",
    "unify",
    "vector_parts",
]

_NAME = re.compile(r"[A-Za-z_][\w:.]*")
_VECTOR = re.compile(
    r"(bool|half|float|double|int|uint|(?:u?int|float)(?:8|16|32|64)_t)([1-4])"
)
_NUMBER = re.compile(
    r"(?:0[xX][0-9a-fA-F]+|0[bB][01]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)"
)


def split_arguments(text: str) -> list[str]:
    """``text`` split at its commas outside brackets."""
    parts, depth, current = [], 0, ""
    for character in text:
        if character in "<([":
            depth += 1
        elif character in ">)]":
            depth -= 1
        if character == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += character
    if current.strip():
        parts.append(current.strip())
    return parts


def split_generic(name) -> tuple[str, list[str] | None]:
    """``("Pair", ["int", "float"])`` for ``Pair<int, float>``, and ``(name, None)`` for a plain name."""
    text = str(name or "").strip()
    start = text.find("<")
    if start < 0 or not text.endswith(">"):
        return text, None
    return text[:start].strip(), split_arguments(text[start + 1 : -1])


def _brackets(name) -> tuple[str, str]:
    text = str(name or "").strip()
    depth, end = 0, len(text)
    if not text.endswith("]"):
        return text, ""
    for index, character in enumerate(text):
        if character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
        elif character == "[" and depth == 0:
            end = index
            break
    return text[:end].strip(), text[end:]


def strip_array(name) -> str:
    return _brackets(name)[0]


def array_element(name) -> str | None:
    """The type of an element of the array type ``name``: ``T[3]`` for ``T[2][3]``."""
    base, brackets = _brackets(name)
    if brackets:
        return base + brackets[brackets.index("]") + 1 :]
    generic, arguments = split_generic(base)
    if generic == "Array" and arguments and len(arguments) == 2:
        return arguments[0]
    return None


def array_length(name) -> str | None:
    base, brackets = _brackets(name)
    if brackets:
        return brackets[1 : brackets.index("]")].strip()
    generic, arguments = split_generic(base)
    if generic == "Array" and arguments and len(arguments) == 2:
        return arguments[1]
    return None


def vector_parts(name) -> tuple[str, str] | None:
    """``("float", "3")`` for ``float3`` and ``vector<float, 3>``."""
    match = _VECTOR.fullmatch(str(name or ""))
    if match:
        return match.group(1), match.group(2)
    generic, arguments = split_generic(name)
    if generic == "vector" and arguments and len(arguments) == 2:
        return arguments[0], arguments[1]
    return None


_MATRIX = re.compile(
    r"((?:u?int|float)(?:8|16|32|64)_t|half|float|double|int|uint|bool)([1-4])x([1-4])"
)


def matrix_parts(name) -> tuple[str, str, str] | None:
    """``("float", "3", "4")`` for ``float3x4`` and ``matrix<float, 3, 4>``."""
    match = _MATRIX.fullmatch(str(name or ""))
    if match:
        return match.group(1), match.group(2), match.group(3)
    generic, arguments = split_generic(name)
    if generic == "matrix" and arguments and len(arguments) in (3, 4):
        return arguments[0], arguments[1], arguments[2]
    return None


_GENERIC_VECTOR = re.compile(
    r"\bvector<\s*(bool|half|float|double|int|uint|(?:u?int|float)(?:8|16|32|64)_t)\s*,\s*([2-4])\s*>"
)


_SIZED_VECTOR = re.compile(r"\b(u?int)(8|16|64)_t([2-4])\b")


def sized_vector_names(name) -> str:
    """``name`` with ``float3`` for ``vector<float, 3>``, as in ``StructuredBuffer<vector<float, 3>>``.

    The vectors of 8-, 16- and 64-bit integers get CrossGL's names: ``u8vec4`` for ``uint8_t4``.
    """
    text = _GENERIC_VECTOR.sub(r"\1\2", str(name))
    return _SIZED_VECTOR.sub(
        lambda found: f"{'u' if found[1] == 'uint' else 'i'}{found[2]}vec{found[3]}",
        text,
    )


def literal_type(text) -> str | None:
    """The Slang type of the literal ``text``."""
    text = str(text)
    if text in ("true", "false"):
        return "bool"
    match = _NUMBER.fullmatch(text)
    if match is None:
        return None
    suffix = match.group(1).lower()
    if text[:2].lower() == "0x":
        digits = text.rstrip("uUlL")
        suffix = text[len(digits) :].lower()
        return "uint" if "u" in suffix else "int"
    if any(mark in text for mark in ".eE") or suffix in ("f", "h", "lf", "hf"):
        return {"h": "half", "hf": "half", "lf": "double", "l": "double"}.get(
            suffix, "float"
        )
    if "l" in suffix or "z" in suffix:
        return "uint64_t" if "u" in suffix else "int64_t"
    return "uint" if "u" in suffix else "int"


_INTEGER_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}


_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
}


def evaluated(text: str, constant) -> int | None:
    """The value of the integer expression ``text``, whose names ``constant`` looks up, or ``None``."""

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            return constant(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = value(node.operand)
            return None if inner is None else -inner
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = value(node.operand)
            return None if inner is None else not inner
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, right = value(node.left), value(node.comparators[0])
            chosen = _COMPARISONS.get(type(node.ops[0]))
            if None in (left, right, chosen):
                return None
            return chosen(left, right)
        if isinstance(node, ast.BoolOp):
            parts = [value(item) for item in node.values]
            if None in parts:
                return None
            joined = all if isinstance(node.op, ast.And) else any
            return joined(bool(part) for part in parts)
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") in ("bool", "int")
            and len(node.args) == 1
        ):
            inner = value(node.args[0])
            if inner is None:
                return None
            return bool(inner) if node.func.id == "bool" else int(inner)
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if right == 0:
                    return None
                quotient = abs(left) // abs(right) * (1 if left * right >= 0 else -1)
                return (
                    left - quotient * right
                    if isinstance(node.op, ast.Mod)
                    else quotient
                )
            if isinstance(node.op, (ast.LShift, ast.RShift)) and not 0 <= right < 64:
                return None
            chosen = _INTEGER_OPERATORS.get(type(node.op))
            return chosen(left, right) if chosen else None
        return None

    try:
        text = re.sub(r"!(?!=)", " not ", text).replace("&&", " and ")
        text = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", text))
        return value(ast.parse(text.replace("||", " or ").strip(), mode="eval").body)
    except (SyntaxError, ValueError):
        return None


def substitute(text: str, values: dict[str, str]) -> str:
    """``text`` with each generic parameter in ``values`` replaced, a vector of a scalar respelled ``float3``."""

    def replaced(match):
        name = match.group(0)
        head, mark, rest = name.partition("::" if "::" in name else ".")
        return f"{values[head]}{mark}{rest}" if head in values else name

    result = _NAME.sub(replaced, str(text))
    base, arguments = split_generic(result)
    if base == "vector" and arguments and len(arguments) == 2:
        if _VECTOR.fullmatch(arguments[0] + arguments[1]):
            # A vector of one component is its number.
            return arguments[0] + arguments[1].replace("1", "")
    return result


def type_identifier(base: str, arguments) -> str:
    """The name of the concrete copy of ``base`` for ``arguments``: ``Pair_int_float3``."""
    parts = [re.sub(r"\W+", "_", str(part)).strip("_") for part in arguments]
    return "_".join([base, *(part or "0" for part in parts)])


def unify(pattern, actual, names, found: dict[str, str]) -> bool:
    """Match the parameter type ``pattern`` with the argument type ``actual``, adding to ``found``.

    ``names`` are the generic parameters to find. Returns whether the two agree.
    """
    pattern, actual = str(pattern or "").strip(), str(actual or "").strip()
    if pattern in names:
        return found.setdefault(pattern, actual) == actual
    if pattern == actual:
        return True
    if pattern.endswith("*") and actual.endswith("*"):
        return unify(pattern[:-1], actual[:-1], names, found)
    pattern_element, actual_element = array_element(pattern), array_element(actual)
    if pattern_element and actual_element:
        return unify(pattern_element, actual_element, names, found) and unify(
            array_length(pattern), array_length(actual), names, found
        )
    for parts in (vector_parts, matrix_parts):
        pattern_parts, actual_parts = parts(pattern), parts(actual)
        if pattern_parts and actual_parts:
            return all(
                unify(left, right, names, found)
                for left, right in zip(pattern_parts, actual_parts)
            )
    base, arguments = split_generic(pattern)
    other, values = split_generic(actual)
    if arguments is None or values is None or base != other:
        return False
    return len(arguments) == len(values) and all(
        unify(left, right, names, found) for left, right in zip(arguments, values)
    )
