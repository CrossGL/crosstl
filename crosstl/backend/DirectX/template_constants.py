"""Integer constant expressions in the arguments of HLSL templates.

``Ring<float, N * 2>`` and ``Pow<K - 1>::value`` name their instances by value, so an argument has to be evaluated
before its instance is known. Values follow C++: division truncates towards zero, and a value is converted to the
type it initializes.
"""

from __future__ import annotations

import ast as python_ast
import operator
import re

from ..common_ast import (
    BinaryOpNode,
    CastNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = [
    "INTEGER_WIDTHS",
    "UNSIGNED_TYPES",
    "ConstantExpressions",
    "StaticMembers",
    "converted",
]

UNSIGNED_TYPES = frozenset({"uint", "uint16_t", "uint64_t", "min16uint"})
INTEGER_WIDTHS = {
    "int": 32,
    "uint": 32,
    "int16_t": 16,
    "uint16_t": 16,
    "int64_t": 64,
    "uint64_t": 64,
}


class _NotConstant(Exception):
    """An expression has no value during translation."""


def _divide(left, right):
    quotient = abs(left) // abs(right)
    return quotient if (left < 0) == (right < 0) else -quotient


_BINARY = {
    python_ast.Add: operator.add,
    python_ast.Sub: operator.sub,
    python_ast.Mult: operator.mul,
    python_ast.Div: _divide,
    python_ast.Mod: lambda left, right: left - right * _divide(left, right),
    python_ast.LShift: operator.lshift,
    python_ast.RShift: operator.rshift,
    python_ast.BitAnd: operator.and_,
    python_ast.BitOr: operator.or_,
    python_ast.BitXor: operator.xor,
    python_ast.Eq: operator.eq,
    python_ast.NotEq: operator.ne,
    python_ast.Lt: operator.lt,
    python_ast.LtE: operator.le,
    python_ast.Gt: operator.gt,
    python_ast.GtE: operator.ge,
}
_UNARY = {
    python_ast.USub: operator.neg,
    python_ast.UAdd: operator.pos,
    python_ast.Invert: operator.invert,
    python_ast.Not: operator.not_,
}


def converted(value, kind):
    """``value`` converted to the integer type or ``bool`` ``kind``."""
    if value is None or kind not in INTEGER_WIDTHS:
        return int(bool(value)) if value is not None and kind == "bool" else value
    width = INTEGER_WIDTHS[kind]
    value &= (1 << width) - 1
    if kind not in UNSIGNED_TYPES and value >> (width - 1):
        value -= 1 << width
    return value


class ConstantExpressions:
    """Evaluates integer constants of a program.

    The subclass has ``resolve_text(text)``, which names the instances that ``text`` spells, ``lineage(name)``, which
    yields a structure and its bases, and the tables ``enumerators`` and ``constants`` of the file scope's values.
    """

    def __init__(self):
        self.enumerators, self.constants, self.static_values = {}, {}, {}
        self.member_scope = None

    def constant(self, expression, names=None):
        """The integer value of a constant expression (a node or its spelling), else ``None``."""
        if isinstance(expression, (bool, int)):
            return int(expression)
        if isinstance(expression, str):
            return self._constant_text(expression, names)
        if isinstance(expression, UnaryOpNode):
            operand = self.constant(expression.operand, names)
            operation = {"-": operator.neg, "+": operator.pos, "~": operator.invert}
            if operand is None or getattr(expression, "is_postfix", False):
                return None
            if expression.op == "!":
                return int(not operand)
            applied = operation.get(expression.op)
            return applied(operand) if applied is not None else None
        if isinstance(expression, BinaryOpNode):
            left = self.constant(expression.left, names)
            right = self.constant(expression.right, names)
            if left is None or right is None:
                return None
            return self._constant_text(f"({left}) {expression.op} ({right})", names)
        if isinstance(expression, CastNode) or (
            isinstance(expression, VectorConstructorNode) and len(expression.args) == 1
        ):
            cast = isinstance(expression, CastNode)
            target = expression.target_type if cast else expression.type_name
            if target not in INTEGER_WIDTHS and target != "bool":
                return None
            value = self.constant(
                expression.expression if cast else expression.args[0], names
            )
            return converted(value, target)
        return None

    def _constant_text(self, text, names=None):
        text = self.resolve_text(text).strip()
        text = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", text)
        known = {}

        def name(match):
            spelled = re.sub(r"\s+", "", match.group(0))
            if spelled in {"true", "false"}:
                return spelled.capitalize()
            key = f"_{len(known)}"
            known[key] = spelled
            return key

        text = re.sub(r"(?<!\w)[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*", name, text)
        text = text.replace("&&", " and ").replace("||", " or ")
        text = re.sub(r"!(?!=)", " not ", text)
        try:
            tree = python_ast.parse(text.strip(), mode="eval").body
            return int(
                self._evaluate(
                    tree, lambda key: self._named_constant(known[key], names)
                )
            )
        except (
            _NotConstant,
            SyntaxError,
            ValueError,
            KeyError,
            ZeroDivisionError,
        ):
            return None

    def _named_constant(self, name, names):
        for table in (
            names or {},
            self.member_scope or {},
            self.enumerators,
            self.constants,
        ):
            if name in table:
                return table[name]
        if name not in self.static_values:
            self.static_values[name] = self._static_value(*name.rpartition("::")[::2])
        value = self.static_values[name]
        if value is None:
            raise _NotConstant(name)
        return value

    def _static_value(self, owner, member):
        """The value of a static member: its initializer names its own structure's members without a qualifier."""
        for struct in self.lineage(owner) if owner else ():
            for declaration in struct.members or []:
                if (
                    isinstance(declaration, VariableNode)
                    and declaration.name == member
                    and declaration.value is not None
                ):
                    scope = StaticMembers(self, struct.name)
                    return converted(
                        self.constant(declaration.value, scope), declaration.vtype
                    )
        return None

    def _evaluate(self, tree, lookup):
        if isinstance(tree, python_ast.Constant) and isinstance(tree.value, int):
            return tree.value
        if isinstance(tree, python_ast.Name):
            return lookup(tree.id)
        if isinstance(tree, python_ast.UnaryOp):
            return _UNARY[type(tree.op)](self._evaluate(tree.operand, lookup))
        if isinstance(tree, python_ast.BinOp):
            return _BINARY[type(tree.op)](
                self._evaluate(tree.left, lookup), self._evaluate(tree.right, lookup)
            )
        if isinstance(tree, python_ast.Compare) and len(tree.ops) == 1:
            return _BINARY[type(tree.ops[0])](
                self._evaluate(tree.left, lookup),
                self._evaluate(tree.comparators[0], lookup),
            )
        if isinstance(tree, python_ast.BoolOp):
            values = [bool(self._evaluate(value, lookup)) for value in tree.values]
            return (all if isinstance(tree.op, python_ast.And) else any)(values)
        raise _NotConstant(python_ast.dump(tree))


class StaticMembers:
    """The static members of a structure, looked up by their plain names while one is evaluated."""

    def __init__(self, instances, owner):
        self.instances, self.owner = instances, owner

    def _member(self, name):
        for struct in self.instances.lineage(self.owner):
            for member in struct.members or []:
                if getattr(member, "name", None) == name:
                    return member
        return None

    def __contains__(self, name):
        member = self._member(name)
        return member is not None and member.value is not None

    def __getitem__(self, name):
        value = self.instances.constant(self._member(name).value, self)
        if value is None:
            raise _NotConstant(name)
        return value
