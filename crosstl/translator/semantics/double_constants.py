"""Constant arithmetic that the source computes in ``double``, written with ``double`` constants.

CrossGL's ``1.0 / 3.0`` is ``float`` arithmetic, as in GLSL and Slang. Other languages compute it in 64 bits where a
``double`` is wanted: C++ and OpenCL C give an unsuffixed literal the type ``double`` ([lex.fcon]/4, OpenCL C 3.0
section 6.2.1), HLSL evaluates arithmetic on literals in 64 bits, and Rust's and Mojo's literals take the type of
their place. The importers read the literals alike, so ``double third = 1.0 / 3.0;`` of a CUDA kernel became
0.3333333432674408.

:func:`write_double_constants` changes what a ``double`` context reads (the places that
:mod:`.double_literals` lists):

- Arithmetic on unsuffixed literals alone becomes the literal of its value, computed in binary64. CrossGL gives an
  unsuffixed literal the type of its place, so it keeps all digits there.
- In CUDA, HIP and OpenCL C, the literals in ``f * 0.1`` and ``sqrt(2.0)`` become ``double(0.1)`` and
  ``double(2.0)``, so the operation computes in ``double`` as in the source. In HLSL and Rust ``f * 0.1`` is ``float``
  arithmetic, whose result is converted.
- The arms of ``c ? 0.7 : 0.1`` become ``double(0.7)`` and ``double(0.1)`` in HLSL and SPIR-V output, for every source:
  DXC and the SPIR-V generator give a conditional with two literal arms the type ``float``.

A suffixed literal is a ``float`` and stays as it is, and so is arithmetic whose result a ``float`` context reads.
"""

from __future__ import annotations

import math
import operator

from .. import ast as A
from .double_literals import DoubleLiterals
from .hub_types import HubType, call_name
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = [
    "ARITHMETIC",
    "DOUBLE_LITERAL_SOURCES",
    "literal_value",
    "write_double_constants",
]

# Sources whose unsuffixed literal is a ``double``, and the ones that compute with literals alone in 64 bits.
DOUBLE_LITERAL_SOURCES = frozenset({"cuda", "hip", "opencl"})
_WIDE_LITERAL_SOURCES = DOUBLE_LITERAL_SOURCES | {"directx", "hlsl", "mojo", "rust"}
ARITHMETIC = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
}
# C functions of one or more floating operands with a ``double`` form that CrossGL has under the same name.
_FUNCTIONS = frozenset(
    "acos acosh asin asinh atan atan2 atanh cbrt ceil cos cosh erf erfc exp exp2 expm1 abs fabs floor fma fmax fmin fmod "
    "hypot inversesqrt log log10 log1p log2 max min pow rsqrt sin sinh sqrt tan tanh trunc".split()
)


def literal_value(expr):
    """The binary64 value of arithmetic on literals, or ``None``; a suffixed literal makes it ``float`` arithmetic."""
    if isinstance(expr, A.LiteralNode):
        value = expr.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        suffixed = expr.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None
        return None if suffixed else value
    if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
        value = literal_value(expr.operand)
        return value if value is None or expr.op == "+" else -value
    if isinstance(expr, A.BinaryOpNode) and expr.op in ARITHMETIC:
        left, right = literal_value(expr.left), literal_value(expr.right)
        # Arithmetic on two integers is integer arithmetic.
        if None in (left, right) or isinstance(left, int) and isinstance(right, int):
            return None
        try:
            value = ARITHMETIC[expr.op](float(left), float(right))
        except (OverflowError, ZeroDivisionError):
            return None
        return value if math.isfinite(value) else None
    return None


def _is_arithmetic(expr):
    if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
        return _is_arithmetic(expr.operand)
    return isinstance(expr, A.BinaryOpNode)


class _DoubleConstants(DoubleLiterals):
    def __init__(self, program, source, target):
        super().__init__(program)
        self.folds = source in _WIDE_LITERAL_SOURCES
        self.literals_are_doubles = source in DOUBLE_LITERAL_SOURCES
        self.types_arms = target in ("directx", "vulkan")
        self.replacements = {}

    def literal(self, value, like):
        """The literal ``value``, with its sign outside, as every generator writes it."""
        literal = A.LiteralNode(abs(value), A.PrimitiveType("float"))
        literal.source_location = like.source_location
        return A.UnaryOpNode("-", literal) if math.copysign(1.0, value) < 0 else literal

    def double(self, expr):
        """``expr``, a constant, converted to ``double``."""
        value = literal_value(expr)
        converted = call("double", [self.literal(float(value), expr)])
        converted.source_location = expr.source_location
        converted.annotations["cgl_rule_type"] = HubType("f", 64)
        self.replacements[id(expr)] = converted

    def is_float_constant(self, expr):
        return (
            isinstance(literal_value(expr), float) and id(expr) not in self.replacements
        )

    def widen(self, expr):
        if expr is None or id(expr) in self.replacements:
            return
        value = literal_value(expr)
        if value is not None:
            if self.folds and isinstance(value, float) and _is_arithmetic(expr):
                self.replacements[id(expr)] = self.literal(value, expr)
        elif isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
            self.widen(expr.operand)
        elif isinstance(expr, A.TernaryOpNode):
            self.widen_arms(expr)
        elif self.literals_are_doubles and not self.is_double(expr):
            if isinstance(expr, A.BinaryOpNode) and expr.op in ARITHMETIC:
                self.widen_operands((expr.left, expr.right))
            elif (
                isinstance(expr, A.FunctionCallNode)
                and call_name(expr) in _FUNCTIONS
                and call_name(expr) not in self.functions
            ):
                self.widen_operands(expr.arguments or [])

    def widen_operands(self, operands):
        """Make the operands of one operation ``double`` where a literal among them makes it one."""
        beside_a_double = any(self.is_double(operand) for operand in operands)
        for operand in operands:
            if self.is_float_constant(operand) and not beside_a_double:
                self.double(operand)
            else:
                self.widen(operand)

    def widen_arms(self, conditional):
        arms = (conditional.true_expr, conditional.false_expr)
        constants = [self.is_float_constant(arm) for arm in arms]
        for arm, is_constant in zip(arms, constants):
            if is_constant and self.types_arms and all(constants):
                if self.folds or isinstance(arm, A.LiteralNode):
                    self.double(arm)
            else:
                self.widen(arm)

    def is_double(self, expr):
        inferred = self.scope.infer(expr)
        return inferred is not None and inferred.kind == "f" and inferred.bits == 64

    def apply(self):
        pending = [self.program]
        while pending and self.replacements:
            node = pending.pop()
            for field, key in child_slot_list(node):
                child = get_child(node, field, key)
                replacement = self.replacements.get(id(child))
                if replacement is not None:
                    set_child(node, field, key, replacement)
                elif isinstance(child, A.ASTNode):
                    pending.append(child)


def write_double_constants(program, source, target) -> int:
    """Write the constant arithmetic of ``program`` that ``source`` computes in ``double``; returns the changes."""
    source = str(source or "").lower()
    if target == "directx" and source in ("directx", "hlsl"):
        return 0
    walker = _DoubleConstants(program, source, target)
    if not (walker.folds or walker.types_arms):
        return 0
    walker.run_program()
    walker.apply()
    return len(walker.replacements)
