"""Conversions between 16-bit values and wider ones in HLSL output, written out where a source makes them implicitly.

HLSL, Slang and GLSL convert ``half2`` to ``float2`` between the operands of an operator and the arguments of a
built-in such as ``lerp`` (HLSL "Type conversion rules"; GLSL 4.60 section 4.1.10). The HLSL generator computes 16-bit
values with C's rules for scalars and refuses vectors of two types, because Metal does not convert them.
:func:`convert_narrow_operands` therefore writes ``float2(h) + f`` for ``h + f``, and ``h = half2(float2(h) * f)`` for
``h *= f``.

CUDA's and HIP's ``half`` is a class with a conversion to ``float`` and one from it, so ``half * float`` is ambiguous.
For these targets a ``half`` beside a wider scalar is converted as well, from any source.

HLSL gives a literal beside a 16-bit value that value's type. ``c ? h : 0.1`` of a source where ``0.1`` is a ``float``
becomes ``c ? float(h) : 0.1``.

Two 16-bit integer types, other literals, and operands whose type cannot be inferred stay as they are.
"""

from __future__ import annotations

import functools

from .. import ast as A
from .hub_types import (
    SAME_AS_ARGUMENTS,
    HubType,
    arithmetic_result,
    call_name,
    iter_functions,
)
from .rewrite import call, clone, is_pure, set_child
from .scoped_walk import ScopedWalker

__all__ = ["convert_narrow_operands"]

_SOURCES = frozenset({"directx", "hlsl", "slang", "opengl", "glsl"})
_HALF_CLASSES = frozenset({"cuda", "hip"})
_NARROW = {
    ("f", 16): ("f16vec", "float16"),
    ("i", 16): ("i16vec", "int16_t"),
    ("u", 16): ("u16vec", "uint16_t"),
}
_NAMES = _NARROW | {
    ("f", 32): ("vec", "float"),
    ("f", 64): ("dvec", "double"),
    ("i", 32): ("ivec", "int"),
    ("u", 32): ("uvec", "uint"),
}
_OPERATORS = frozenset(
    ["+", "-", "*", "/", "%", "&", "|", "^", "<", ">", "<=", ">=", "==", "!="]
)
_CALLS = SAME_AS_ARGUMENTS - {"select"} | {"dot", "distance", "reflect"}


def _converted(value, target: HubType):
    vector, scalar = _NAMES[target.kind, target.bits]
    result = call(scalar if target.lanes == 1 else f"{vector}{target.lanes}", [value])
    result.annotations["cgl_rule_type"] = target
    return result


class _Operands(ScopedWalker):
    infers_locals = True

    def _common(self, operands):
        """The type that ``operands`` convert to, or ``None`` when none of them is converted here."""
        types = [
            self.scope.infer(operand)
            for operand in operands
            if not isinstance(operand, A.LiteralNode)
        ]
        if None in types or len({value.lanes for value in types} - {1}) > 1:
            return None
        names = {(value.kind, value.bits) for value in types}
        if len(names) == 1 or not names & set(_NARROW) or names - set(_NAMES):
            return None
        if names <= {("i", 16), ("u", 16)}:
            return None
        common = types[0]
        for value in types[1:]:
            common = arithmetic_result(common, value)
        return common

    def _convert(self, operand, common):
        value = self.scope.infer(operand)
        if isinstance(operand, A.LiteralNode) or value.scalar == common.scalar:
            return operand
        return _converted(operand, common.with_lanes(value.lanes))

    def _visit_operator(self, node):
        common = self._common((node.left, node.right))
        if common is not None and common.lanes > 1:
            set_child(node, "left", None, self._convert(node.left, common))
            set_child(node, "right", None, self._convert(node.right, common))

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode):
            if node.op in _OPERATORS:
                self._visit_operator(node)
        elif isinstance(node, A.FunctionCallNode):
            if call_name(node) in _CALLS and call_name(node) not in self.functions:
                common = self._common(node.arguments)
                if common is not None:
                    for index, argument in enumerate(node.arguments):
                        converted = self._convert(argument, common)
                        set_child(node, "arguments", index, converted)
                        if node.args is not node.arguments:
                            set_child(node, "args", index, converted)
        elif isinstance(node, A.AssignmentNode) and node.operator[:-1] in _OPERATORS:
            self._visit_assignment(node)

    def _visit_assignment(self, node):
        target = self.scope.infer(node.target)
        common = self._common((node.target, node.value))
        if common is None or common.lanes == 1 or common == target:
            return
        if not is_pure(node.target):
            return
        operation = A.BinaryOpNode(clone(node.target), node.operator[:-1], node.value)
        self._visit_operator(operation)
        node.operator = "="
        node.value = node.right = _converted(operation, target)


class _Halves(_Operands):
    """Converts a scalar ``half`` beside a wider value; the generators convert the operands of vectors."""

    def _common(self, operands):
        types = [self.scope.infer(operand) for operand in operands]
        if None in types or any(value.lanes > 1 for value in types):
            return None
        names = {(value.kind, value.bits) for value in types}
        if ("f", 16) not in names or len(names) == 1 or names - set(_NAMES):
            return None
        return functools.reduce(arithmetic_result, types)

    def _convert(self, operand, common):
        value = self.scope.infer(operand)
        if value.scalar == common.scalar or (
            isinstance(operand, A.LiteralNode) and common.bits > 16
        ):
            return operand
        return _converted(operand, common)

    def _visit_operator(self, node):
        common = self._common((node.left, node.right))
        if common is not None:
            set_child(node, "left", None, self._convert(node.left, common))
            set_child(node, "right", None, self._convert(node.right, common))

    def visit(self, node):
        if isinstance(node, A.TernaryOpNode):
            common = self._common((node.true_expr, node.false_expr))
            if common is not None:
                for name in ("true_expr", "false_expr"):
                    value = self._convert(getattr(node, name), common)
                    set_child(node, name, None, value)
        super().visit(node)

    def _visit_assignment(self, node):
        common = self._common((node.target, node.value))
        if common is None:
            return
        target = self.scope.infer(node.target)
        if target == common:
            value = self._convert(node.value, common)
        elif is_pure(node.target):
            operation = A.BinaryOpNode(
                clone(node.target), node.operator[:-1], node.value
            )
            self._visit_operator(operation)
            value, node.operator = _converted(operation, target), "="
        else:
            return
        node.value = node.right = value


def _is_literal(node):
    """Whether HLSL takes ``node`` as a literal, which has no type of its own beside a 16-bit value."""
    if isinstance(node, A.UnaryOpNode):
        return _is_literal(node.operand)
    if isinstance(node, A.BinaryOpNode):
        return _is_literal(node.left) and _is_literal(node.right)
    return isinstance(node, A.LiteralNode)


class _LiteralSelections(ScopedWalker):
    """Converts the 16-bit value of ``c ? h : 0.1``, where HLSL would round the literal to the ``half``'s type."""

    def visit(self, node):
        if not isinstance(node, A.TernaryOpNode):
            return
        values = {"true_expr": node.true_expr, "false_expr": node.false_expr}
        numbers = [name for name, value in values.items() if not _is_literal(value)]
        if len(numbers) != 1:
            return
        number = self.scope.infer(values.pop(numbers[0]))
        literal = self.scope.infer(*values.values())
        if number is None or literal is None:
            return
        common = arithmetic_result(number, literal)
        if (
            number.bits == 16
            and common.bits > 16
            and (common.kind, common.bits) in _NAMES
        ):
            value = _converted(
                getattr(node, numbers[0]), common.with_lanes(number.lanes)
            )
            set_child(node, numbers[0], None, value)


def convert_narrow_operands(program, source, target) -> None:
    """Write out the conversions of 16-bit operands of ``program`` for HLSL, CUDA and HIP output."""
    if target == "directx":
        _LiteralSelections(program).run_program()
    if target in _HALF_CLASSES:
        walker = _Halves(program)
    elif target == "directx" and str(source or "").lower() in _SOURCES:
        walker = _Operands(program)
    else:
        return
    walker.functions = {function.name for function in iter_functions(program)}
    walker.run_program()
