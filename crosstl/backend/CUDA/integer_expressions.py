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
from .parameter_defaults import parameter_default
from .record_types import parameter_name, parameter_type

__all__ = [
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
# ``long`` has the width of ``long long`` on the 64-bit Linux that the importers follow.
_SIGNED = (INT, "long", LONG)
_KINDS = (*_SIGNED, UNSIGNED, "unsigned long", UNSIGNED_LONG)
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
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"})
_MAX_CALLS = 64


class _Unknown(Exception):
    """The expression is not constant, or names something that is not known here."""


def _bits(vtype):
    """``(bits, signed)`` of an integral type."""
    name = _unqualified(vtype)
    words = name.split()
    if name == "bool":
        return 1, False
    kind = promoted_type(name)
    if kind not in _KINDS:
        raise _Unknown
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


def _unqualified(vtype):
    return " ".join(word for word in str(vtype).split() if word not in _QUALIFIERS)


def is_integral(vtype):
    try:
        return bool(_bits(vtype))
    except _Unknown:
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
    if kind in _SIGNED and number == -(1 << (31 if kind == INT else 63)):
        return BinaryOpNode(integer_literal(number + 1, vtype), "-", "1")
    suffix = "LL" if "long" in str(kind) else ""
    if kind in (UNSIGNED, "unsigned long", UNSIGNED_LONG):
        suffix = f"U{suffix}" if suffix else "u"
    if number < 0:
        return UnaryOpNode("-", f"{-number}{suffix}")
    return f"{number}{suffix}"


def _computed(number, vtype):
    """The result ``number`` of an operation in ``vtype``. A signed one that overflows is not constant."""
    if vtype in _SIGNED and not fits(number, vtype):
        raise _Unknown
    return convert(number, vtype), vtype


def evaluate(node, lookup, function=None):
    """``(value, type)`` of ``node``, an expression of the source program.

    ``None`` when it is not constant or names something that is not known here. ``lookup(name)`` gives the same for a
    name. ``function(name)`` gives a ``constexpr`` function with the ``lookup`` and ``function`` of the place where it
    is defined, or ``None``.
    """
    try:
        return _Evaluator(lookup, function or (lambda name: None), 0).value(node)
    except _Unknown:
        return None


class _Evaluator:
    def __init__(self, lookup, function, depth, names=None):
        if depth > _MAX_CALLS:
            raise _Unknown
        self.outer, self.function, self.depth = lookup, function, depth
        # The parameters and variables of the function that is evaluated, for each block that is open.
        self.scopes = [names or {}]

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return self.outer(name)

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
            number = self.value(node.true_expr if condition else node.false_expr)[0]
            vtype = self.type_of(node)
            return convert(number, vtype), vtype
        if isinstance(node, CastNode):
            return self.cast(node.target_type, node.expression)
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            return self.call(node)
        raise _Unknown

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
                raise _Unknown from error
            if len(character) == 1 and ord(character) < 128:
                return ord(character), "char"
            raise _Unknown
        kind = literal_type(text)
        if kind is None or not is_integral(kind):
            raise _Unknown
        try:
            digits = integer_literal_parts(text.replace("'", ""), legacy_octal=True)[0]
        except IntegerLiteralError as error:
            raise _Unknown from error
        return int(digits, 10 if digits.isdigit() else 0), kind

    def unary(self, operator, operand):
        number, vtype = self.value(operand)
        if operator == "!":
            return int(not number), "bool"
        results = {"+": number, "-": -number, "~": ~number}
        if operator not in results:
            raise _Unknown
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
                raise _Unknown
            if operator == ">>":
                return a >> b, vtype
            # A bit may reach the sign of a signed type, but not leave it.
            if vtype in _SIGNED and not 0 <= a << b < 1 << _bits(vtype)[0]:
                raise _Unknown
            return convert(a << b, vtype), vtype
        vtype = arithmetic_type(left_type, right_type)
        a, b = convert(a, vtype), convert(b, vtype)
        if operator in _COMPARISONS:
            return int(_COMPARISONS[operator](a, b)), "bool"
        if operator in ("/", "%"):
            if b == 0:
                raise _Unknown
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
            raise _Unknown
        return _computed(results[operator], vtype)

    def type_of(self, node):
        """The type of ``node``, which is not evaluated: ``true ? 0 : 1u / 0`` is an ``unsigned int`` ([expr.cond]p7)."""
        if isinstance(node, UnaryOpNode):
            if node.op == "!":
                return "bool"
            return self.arithmetic(self.type_of(node.operand))
        if isinstance(node, BinaryOpNode):
            if node.op in ("&&", "||") or node.op in _COMPARISONS:
                return "bool"
            if node.op not in _ARITHMETIC:
                raise _Unknown
            left = self.type_of(node.left)
            if node.op in ("<<", ">>"):
                return self.arithmetic(left)
            return self.arithmetic(left, self.type_of(node.right))
        if isinstance(node, TernaryOpNode):
            left, right = self.type_of(node.true_expr), self.type_of(node.false_expr)
            return left if left == right else self.arithmetic(left, right)
        if isinstance(node, CastNode):
            return _unqualified(node.target_type)
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            name = node.name.strip()
            if name in ("sizeof", "alignof"):
                return UNSIGNED_LONG
            known = self.function(name)
            if known is not None:
                return _unqualified(known[0].return_type)
            return self.converted_type(node)
        if isinstance(node, str) and self.lookup(node.strip()) is None:
            kind = literal_type(node.strip())
            if kind is not None:
                return kind
        return self.value(node)[1]

    @staticmethod
    def arithmetic(*types):
        """The type of an operation on operands of ``types`` after their conversions."""
        kinds = [promoted_type(vtype) for vtype in types]
        kind = None if None in kinds else kinds[0]
        for other in kinds[1:]:
            kind = kind and arithmetic_type(kind, other)
        if kind is None:
            raise _Unknown
        return kind

    @staticmethod
    def converted_type(node):
        """The type that ``node``, written as a call such as ``short(3)``, converts its operand to."""
        cast = _CAST_NAME.fullmatch(node.name.strip())
        if cast is None or len(node.args or []) != 1:
            raise _Unknown
        return _unqualified(cast["cast"] or cast["name"])

    def cast(self, vtype, operand):
        vtype = _unqualified(vtype)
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
                raise _Unknown
            return folded[0], UNSIGNED_LONG
        known = self.function(name)
        if known is not None:
            written = arguments[
                : len(arguments) - getattr(node, "defaulted", 0)
            ]  # without the defaults that the importer has added
            return self.returned(*known, [self.value(item) for item in written])
        return self.cast(self.converted_type(node), arguments[0])

    def returned(self, function, lookup, functions, arguments):
        """The value that a ``constexpr`` function returns ([dcl.constexpr]), whose names are those of its own place."""
        parameters = function.params or []
        if len(parameters) < len(arguments) or function.body is None:
            raise _Unknown
        # A default argument is evaluated where the function is declared ([dcl.fct.default]p5).
        declared = _Evaluator(lookup, functions, self.depth + 1)
        for parameter in parameters[len(arguments) :]:
            default = parameter_default(parameter)
            if default is None:
                raise _Unknown
            arguments.append(declared.value(default))
        names = {}
        for parameter, (number, _) in zip(parameters, arguments):
            vtype = parameter_type(parameter)
            names[parameter_name(parameter)] = (
                convert(number, vtype),
                _unqualified(vtype),
            )
        found = _Evaluator(lookup, functions, self.depth + 1, names).run(function.body)
        if found is None:
            raise _Unknown
        return convert(found[0], function.return_type), _unqualified(
            function.return_type
        )

    def run(self, statements):
        """The value of the first ``return`` that ``statements``, those of one block, reach."""
        self.scopes.append({})
        found = self.first_return(statements)
        self.scopes.pop()
        return found

    def first_return(self, statements):
        for statement in statements if isinstance(statements, list) else [statements]:
            if isinstance(statement, ReturnNode):
                return self.value(statement.value)
            if isinstance(statement, VariableNode) and statement.value is not None:
                number, vtype = self.value(statement.value)
                vtype = vtype if "auto" in str(statement.vtype) else statement.vtype
                declared = convert(number, vtype), _unqualified(vtype)
                self.scopes[-1][str(statement.name)] = declared
            elif isinstance(statement, IfNode) and not statement.if_chain:
                taken = self.value(statement.condition)[0]
                branch = statement.if_body if taken else statement.else_body
                found = None if branch is None else self.run(branch)
                if found is not None:
                    return found
            else:
                raise _Unknown
        return None
