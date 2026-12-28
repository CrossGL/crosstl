"""Precise floating-point arithmetic in WGSL output.

WGSL lets an implementation reassociate floating-point operations and fuse them (section 15.7.5 "Reassociation and
Fusion"), and has no qualifier that forbids it, while CrossGL's ``precise`` does (GLSL 4.60 section 4.9 "The Precise
Qualifier"). Both need two floating-point operations next to each other. So each addition, subtraction, multiplication
and division of a precisely evaluated function becomes a call of a small function whose result passes through an integer
operation, behind which no floating-point operation can be combined with the next::

    fn cgl_precise_mul_f32(left: f32, right: f32) -> f32 {
        let bits: u32 = bitcast<u32>(left * right);
        let odd: u32 = bits | 1u;
        return bitcast<f32>(bits ^ ((odd * odd) & 4u));
    }

A pair of bit casts alone would not do, because compilers remove it. The square of an odd number is one more than a
multiple of eight, so ``(odd * odd) & 4u`` is always zero and the bits stay as they are, but a compiler that tracks
single bits does not see it.

``half`` operations are computed in ``float`` and rounded, which gives the same value as the operation in ``half``: a
``float`` has more than twice the digits. Functions with ``double``, matrix, ``%``, ``++`` or ``--`` operations keep
their ``precise`` marks, and :func:`crosstl.translator.codegen.precise_evaluation.refuse_precise_evaluation` refuses
them.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.rewrite import call
from .rust_precise_arithmetic import PreciseArithmetic, lower_precise_arithmetic

__all__ = ["lower_wgsl_precise_arithmetic"]


def _vector(scalar, prefix, lanes):
    """The type of ``lanes`` values of ``scalar`` and the name of its constructor."""
    node = A.PrimitiveType(scalar)
    if lanes == 1:
        return node, scalar
    return A.VectorType(node, lanes), f"{prefix}vec{lanes}"


class _GuardedArithmetic(PreciseArithmetic):
    """Writes each operation with an integer operation on the bits of its result."""

    SCALARS = (16, 32)

    def body(self, operator, value):
        lanes = value.lanes
        words, word = _vector("uint", "u", lanes)
        operands = [A.IdentifierNode("left"), A.IdentifierNode("right")]
        if value.bits == 16:
            operands = [
                call(_vector("float", "", lanes)[1], [operand]) for operand in operands
            ]

        def constant(number):
            literal = A.LiteralNode(number, A.PrimitiveType("uint"))
            return literal if lanes == 1 else call(word, [literal])

        def combined(left, symbol, right):
            return A.BinaryOpNode(left, symbol, right)

        bits, odd = A.IdentifierNode("bits"), A.IdentifierNode("odd")
        zero = combined(combined(odd, "*", odd), "&", constant(4))
        result = call("asfloat", [combined(bits, "^", zero)])
        if value.bits == 16:
            result = call(_vector("half", "f16", lanes)[1], [result])
        computed = combined(operands[0], operator, operands[1])
        return A.BlockNode(
            [
                A.VariableNode("bits", words, call("asuint", [computed])),
                A.VariableNode("odd", words, combined(bits, "|", constant(1))),
                A.ReturnNode(result),
            ]
        )

    def annotations(self, _instruction):
        return {}


def lower_wgsl_precise_arithmetic(program):
    """``program``, or a copy whose precisely evaluated functions keep each operation apart from the next."""
    return lower_precise_arithmetic(program, _GuardedArithmetic)[0]
