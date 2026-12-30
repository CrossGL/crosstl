"""Operations on literals that WGSL rejects while other languages compute them.

WGSL evaluates an operation on literals when the shader is created, and an infinity, a NaN or a shift by the width of
the type or more is then an error (WGSL sections 8.7 and 15.7.1). ``1.0 / 0.0`` and ``0.0 / 0.0`` become the bits of
infinity and a quiet NaN, independent of any user declarations named ``INFINITY`` or ``NAN``. A shift takes the lower
five bits of its amount, as HLSL defines it for every amount.
"""

from __future__ import annotations

from .. import ast as A
from ..float_limit_constants import FLOAT_LIMIT_CONSTANTS
from .function_name_collisions import rename_functions
from .non_finite_constants import FLOAT_BIT_CASTS, float_from_bits
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_constant_operations"]

_SHIFTS = frozenset({"<<", ">>", "<<=", ">>="})


def lower_constant_operations(program, target) -> None:
    if target == "wgsl" and isinstance(program, A.ShaderNode):
        # Keep actual calls to user overloads separate from bit casts introduced here and from those
        # read or introduced later by write_non_finite_constants.
        rename_functions(program, FLOAT_BIT_CASTS, by_arity=True)
        _Operations(program).run_program()


def _number(node):
    """The value of a literal with any number of signs before it, or ``None``."""
    sign = 1
    while isinstance(node, A.UnaryOpNode) and node.op in ("-", "+"):
        sign = -sign if node.op == "-" else sign
        node = node.operand
    value = node.value if isinstance(node, A.LiteralNode) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return sign * value


class _Operations(ScopedWalker):
    def visit(self, node):
        if isinstance(node, (A.BinaryOpNode, A.AssignmentNode)):
            self.shift(node)
        for field, key in child_slot_list(node):
            constant = self.quotient(get_child(node, field, key))
            if constant is not None:
                set_child(node, field, key, constant)

    visit_declaration = visit

    def shift(self, node):
        assigns = isinstance(node, A.AssignmentNode)
        if (node.operator if assigns else node.op) not in _SHIFTS:
            return
        value, amount = (
            (node.target, node.value) if assigns else (node.left, node.right)
        )
        count = _number(amount)
        shifted = self.scope.infer(value)
        if not isinstance(count, int) or 0 <= count < 32:
            return
        if shifted is None or shifted.kind not in "iu" or shifted.bits != 32:
            return
        amount = A.LiteralNode(count & 31, A.PrimitiveType("uint"))
        if assigns:
            node.value = amount
        else:
            node.right = amount

    def quotient(self, node):
        if not isinstance(node, A.BinaryOpNode) or node.op != "/":
            return None
        divisor, dividend = _number(node.right), _number(node.left)
        if divisor != 0 or dividend is None:
            return None
        if not isinstance(divisor, float) and not isinstance(dividend, float):
            return None
        if dividend == 0 or dividend != dividend:
            return float_from_bits(FLOAT_LIMIT_CONSTANTS["NAN"].bits)
        constant = float_from_bits(FLOAT_LIMIT_CONSTANTS["INFINITY"].bits)
        negative = (dividend < 0) != str(divisor).startswith("-")
        return A.UnaryOpNode("-", constant) if negative else constant
