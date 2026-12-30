"""The value and type that C++ gives to an integral constant expression of a CUDA or HIP program ([expr.const]).

``~0u >> 28`` is 15 and ``-1 < 0u`` is false only when each operand is converted as C++ does.
"""

from __future__ import annotations

import ast
import re

from ...translator.integer_literals import IntegerLiteralError, integer_literal_parts
from ..common_ast import (
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    IfNode,
    ReturnNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from .arithmetic_types import arithmetic_type, literal_type, promoted_type
from .array_extents import IntegerConstants, fold_integer_constant
from .record_types import parameter_name, parameter_type

__all__ = [
    "UnknownValue",
    "convert",
    "evaluate",
    "fits",
    "integer_literal",
    "integer_type",
    "is_integral",
]

INT, UNSIGNED, LONG, UNSIGNED_LONG = (
    "int",
    "unsigned int",
    "long long",
    "unsigned long long",
)
_QUALIFIERS = frozenset({"const", "constexpr", "static", "inline", "volatile"})
_CHARACTER = re.compile(r"'(?:[^'\\]|\\.[0-9a-fA-F]*)'", re.S)
_CAST_NAME = re.compile(r"(?:static_cast\s*<(?P<cast>[^<>]+)>|(?P<name>[\w ]+))")
_COMPARISONS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}
_MAX_CALLS = 64


class UnknownValue(Exception):
    """The expression is not constant, or names something that is not known here."""


def _bits(vtype):
    """``(bits, signed)`` of an integral type."""
    words = [word for word in str(vtype).split() if word not in _QUALIFIERS]
    name = " ".join(words)
    if name == "bool":
        return 1, False
    kind = promoted_type(name)
    if kind not in (INT, UNSIGNED, LONG, UNSIGNED_LONG):
        raise UnknownValue
    narrow = next(
        (
            bits
            for bits, names in (
                (8, {"char", "uchar", "int8_t", "uint8_t"}),
                (16, {"short", "ushort", "int16_t", "uint16_t"}),
            )
            if names & set(words)
        ),
        None,
    )
    if narrow is not None:
        return narrow, not any(word.startswith("u") for word in words)
    return 64 if "long" in kind else 32, not kind.startswith("unsigned")


def is_integral(vtype):
    try:
        return bool(_bits(vtype))
    except UnknownValue:
        return False


def fits(number, vtype):
    bits, signed = _bits(vtype)
    low, high = (-(1 << bits - 1), 1 << bits - 1) if signed else (0, 1 << bits)
    return low <= number < high


def integer_type(*numbers):
    """The first of ``int``, ``unsigned int`` and the 64-bit types that holds all ``numbers``, or ``None``."""
    return next(
        (
            kind
            for kind in (INT, UNSIGNED, LONG, UNSIGNED_LONG)
            if all(fits(number, kind) for number in numbers)
        ),
        None,
    )


def convert(number, vtype):
    """``number`` as a value of ``vtype`` ([conv.integral])."""
    bits, signed = _bits(vtype)
    if bits == 1:
        return int(bool(number))
    number &= (1 << bits) - 1
    return number - (1 << bits) if signed and number >> bits - 1 else number


def integer_literal(number, vtype):
    """An expression of the type that ``vtype`` promotes to, with the value ``number``."""
    kind = promoted_type(vtype)
    if kind in (INT, LONG) and number == -(1 << (31 if kind == INT else 63)):
        return BinaryOpNode(integer_literal(number + 1, vtype), "-", "1")
    suffix = {UNSIGNED: "u", LONG: "LL", UNSIGNED_LONG: "ULL"}.get(kind, "")
    if number < 0:
        return UnaryOpNode("-", f"{-number}{suffix}")
    return f"{number}{suffix}"


def _computed(number, vtype):
    """The result ``number`` of an operation in ``vtype``. A signed one that overflows is not constant."""
    if vtype in (INT, LONG) and not fits(number, vtype):
        raise UnknownValue
    return convert(number, vtype), vtype


def evaluate(node, lookup, functions=None):
    """``(value, type)`` of ``node``, an expression of the source program.

    ``lookup(name)`` gives the same for a name, or ``None``. ``functions`` has the ``constexpr`` functions by name.
    Raises :class:`UnknownValue`.
    """
    return _Evaluator(lookup, functions or {}, 0).value(node)


class _Evaluator:
    def __init__(self, lookup, functions, depth):
        if depth > _MAX_CALLS:
            raise UnknownValue
        self.lookup, self.functions, self.depth = lookup, functions, depth

    def value(self, node):
        if isinstance(node, bool):
            return int(node), "bool"
        if isinstance(node, (int, str)):
            return self.text(str(node).strip())
        if isinstance(node, UnaryOpNode):
            return self.unary(node.op, node.operand)
        if isinstance(node, BinaryOpNode):
            return self.binary(node.op, node.left, node.right)
        if isinstance(node, TernaryOpNode):
            condition = self.value(node.condition)[0]
            taken = self.value(node.true_expr if condition else node.false_expr)
            return self.conditional(
                taken, node.false_expr if condition else node.true_expr
            )
        if isinstance(node, CastNode):
            return self.cast(node.target_type, node.expression)
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            return self.call(node)
        raise UnknownValue

    def text(self, text):
        found = self.lookup(text)
        if found is not None:
            return found
        if text.startswith("-"):
            return self.unary("-", text[1:])
        if text in ("true", "false"):
            return int(text == "true"), "bool"
        if _CHARACTER.fullmatch(text):
            try:
                character = ast.literal_eval(text)
            except (SyntaxError, ValueError) as error:
                raise UnknownValue from error
            if len(character) == 1 and ord(character) < 128:
                return ord(character), "char"
            raise UnknownValue
        kind = literal_type(text)
        if kind is None or not is_integral(kind):
            raise UnknownValue
        try:
            digits = integer_literal_parts(text.replace("'", ""), legacy_octal=True)[0]
        except IntegerLiteralError as error:
            raise UnknownValue from error
        return int(digits, 10 if digits.isdigit() else 0), kind

    def unary(self, operator, operand):
        number, vtype = self.value(operand)
        if operator == "!":
            return int(not number), "bool"
        results = {"+": number, "-": -number, "~": ~number}
        if operator not in results:
            raise UnknownValue
        return _computed(results[operator], promoted_type(vtype))

    def binary(self, operator, left, right):
        if operator in ("&&", "||"):
            decided = operator == "||"
            if bool(self.value(left)[0]) == decided:
                return int(decided), "bool"
            return int(bool(self.value(right)[0])), "bool"
        (a, left_type), (b, right_type) = self.value(left), self.value(right)
        if operator in ("<<", ">>"):
            vtype = promoted_type(left_type)
            if not 0 <= b < _bits(vtype)[0]:
                raise UnknownValue
            if operator == ">>":
                return a >> b, vtype
            # A bit may reach the sign of a signed type, but not leave it.
            if vtype in (INT, LONG) and not 0 <= a << b < 1 << _bits(vtype)[0]:
                raise UnknownValue
            return convert(a << b, vtype), vtype
        vtype = arithmetic_type(left_type, right_type)
        a, b = convert(a, vtype), convert(b, vtype)
        if operator in _COMPARISONS:
            return int(_COMPARISONS[operator](a, b)), "bool"
        if operator in ("/", "%"):
            if b == 0:
                raise UnknownValue
            quotient = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
            return _computed(quotient if operator == "/" else a - quotient * b, vtype)
        results = {
            "+": a + b,
            "-": a - b,
            "*": a * b,
            "&": a & b,
            "|": a | b,
            "^": a ^ b,
        }
        if operator not in results:
            raise UnknownValue
        return _computed(results[operator], vtype)

    def conditional(self, taken, other):
        """The value ``taken`` in the type that it has together with the operand that is not evaluated."""
        number, vtype = taken
        try:
            other_type = self.value(other)[1]
        except UnknownValue:
            # ``c ? 1 / 0 : 5``: the type matters only where the value would change with it.
            other_type = vtype
            if number < 0 or number > 0x7FFFFFFF:
                raise
        if other_type == vtype:
            return taken
        common = arithmetic_type(vtype, other_type)
        return convert(number, common), common

    def cast(self, vtype, operand):
        vtype = " ".join(word for word in str(vtype).split() if word not in _QUALIFIERS)
        return convert(self.value(operand)[0], vtype), vtype

    def call(self, node):
        name = node.name.strip()
        arguments = node.args or []
        if name in ("sizeof", "alignof"):
            folded = fold_integer_constant(node, IntegerConstants())
            if folded is None and name == "sizeof" and len(arguments) == 1:
                folded = fold_integer_constant(
                    f"sizeof({arguments[0]})", IntegerConstants()
                )
            if folded is None:
                raise UnknownValue
            return folded[0], UNSIGNED_LONG
        function = self.functions.get(name.rsplit("::", 1)[-1])
        if function is not None:
            return self.returned(function, [self.value(item) for item in arguments])
        cast = _CAST_NAME.fullmatch(name)
        if cast is None or len(arguments) != 1:
            raise UnknownValue
        return self.cast(cast["cast"] or cast["name"], arguments[0])

    def returned(self, function, arguments):
        """The value that a ``constexpr`` function returns ([dcl.constexpr])."""
        parameters = function.params or []
        if len(parameters) != len(arguments) or function.body is None:
            raise UnknownValue
        names = {}
        for parameter, (number, _) in zip(parameters, arguments):
            vtype = parameter_type(parameter)
            names[parameter_name(parameter)] = convert(number, vtype), vtype
        inner = _Evaluator(
            lambda name: names.get(name) or self.lookup(name),
            self.functions,
            self.depth + 1,
        )
        found = inner.run(function.body, names)
        if found is None:
            raise UnknownValue
        return convert(found[0], function.return_type), str(function.return_type)

    def run(self, statements, names):
        """The value of the first ``return`` that ``statements`` reach. ``names`` are the variables of the function."""
        for statement in statements if isinstance(statements, list) else [statements]:
            if isinstance(statement, ReturnNode):
                return self.value(statement.value)
            if isinstance(statement, VariableNode) and statement.name not in names:
                number, vtype = self.value(statement.value)
                vtype = vtype if "auto" in str(statement.vtype) else statement.vtype
                names[str(statement.name)] = convert(number, vtype), str(vtype)
            elif isinstance(statement, IfNode) and not statement.if_chain:
                taken = self.value(statement.condition)[0]
                branch = statement.if_body if taken else statement.else_body
                found = None if branch is None else self.run(branch, names)
                if found is not None:
                    return found
            else:
                raise UnknownValue
        return None
