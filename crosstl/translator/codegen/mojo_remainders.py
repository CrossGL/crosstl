"""``%`` and ``fmod``, whose result has the sign of the dividend, in Mojo output.

CrossGL ``%`` is the remainder of the quotient truncated toward zero (:mod:`..semantics.hub_types`), as in C, HLSL, MSL
and WGSL. Mojo's ``%`` is the remainder of the floored quotient, whose sign is the divisor's (Mojo 1.2,
``stdlib/std/simd.mojo``, ``SIMD.__mod__``): ``-7 % 2`` is 1. The two agree for unsigned operands and for literals without
a sign, which keep the operator. Mojo's ``/`` of integers truncates, so a helper computes the rest from it.
"""

from ..ast import BinaryOpNode, LiteralNode
from .mojo_arithmetic_conversions import (
    common_scalar_dtype,
    is_literal,
    is_untyped,
    mojo_scalar_kind,
)

__all__ = [
    "FLOORED_REMAINDER_DEFINITION",
    "FLOORED_REMAINDER_HELPER",
    "REMAINDER_DEFINITION",
    "REMAINDER_HELPER",
    "MojoRemainderMixin",
]

REMAINDER_HELPER = "_crossgl_remainder"
# GLSL ``mod``, the remainder of the floored quotient, of operands whose type is not known.
FLOORED_REMAINDER_HELPER = "_crossgl_floored_remainder"
_UNSIGNED = frozenset({"DType.bool"} | {f"DType.uint{n}" for n in (8, 16, 32, 64)})
# Integer types that C17 section 6.3.1.1 converts to ``int`` before the operation.
_PROMOTED = frozenset({"DType.int8", "DType.int16"})

# The fourth lane of a three-component vector is padding, so its divisor can be zero.
REMAINDER_DEFINITION = f"""def {REMAINDER_HELPER}[T: DType, w: SIMDLength](a: SIMD[T, w], b: SIMD[T, w]) -> SIMD[T, w]:
    comptime if T.is_floating_point():
        return a - b * trunc(a / b)
    elif w == 4:
        return a - b * (a / b.eq(0).select(SIMD[T, w](1), b))
    else:
        return a - b * (a / b)

"""

FLOORED_REMAINDER_DEFINITION = f"""def {FLOORED_REMAINDER_HELPER}[T: DType, w: SIMDLength](a: SIMD[T, w], b: SIMD[T, w]) -> SIMD[T, w]:
    return a - b * floor(a / b)

"""


class MojoRemainderMixin:
    """Remainder members of ``MojoCodeGen``."""

    def mojo_remainder_dtype(self, left, right):
        """The element type of ``left % right`` where Mojo's operator would give the floored remainder, else ``None``."""
        kinds = []
        for operand in (left, right):
            kind = self.expression_result_type(operand)
            info = self.vector_type_info(kind)
            kinds.append(info[0] if info is not None else mojo_scalar_kind(self, kind))
        if None in kinds or all(
            isinstance(side, LiteralNode) for side in (left, right)
        ):
            return None
        dtype = common_scalar_dtype(*kinds)
        if dtype in _PROMOTED:
            return "DType.int32"
        return None if dtype in _UNSIGNED else dtype

    def generate_mojo_remainder(self, expr):
        """``expr``, a ``%``, as a call of the helper; ``None`` where Mojo's operator gives the same value."""
        dtype = self.mojo_remainder_dtype(expr.left, expr.right)
        if dtype is None:
            return None
        sides = (expr.left, expr.right)
        kinds = [self.expression_result_type(side) for side in sides]
        vectors = [self.vector_type_info(kind) for kind in kinds]
        width = max((info[2] for info in vectors if info is not None), default=1)
        scalar = self.mojo_dtype_constructor(dtype)
        operands = []
        for side, kind, vector in zip(sides, kinds, vectors):
            code = self.generate_expression(side)
            if vector is not None:
                if vector[0] != dtype:
                    code = f"({code}).cast[{dtype}]()"
            elif width != 1:
                code = f"SIMD[{dtype}, {width}]({scalar}({code}))"
            # A literal takes the type of the first operand, which gives the helper its parameters.
            elif not is_untyped(side) and mojo_scalar_kind(self, kind) != dtype:
                code = f"{scalar}({code})"
            elif is_untyped(side) and side is expr.left:
                code = f"{scalar}({code})"
            operands.append(code)
        self.required_math_helpers.add(REMAINDER_HELPER)
        return f"{REMAINDER_HELPER}({', '.join(operands)})"

    def generate_mojo_fmod(self, left, right):
        """``fmod(left, right)``, the same remainder of floating-point operands."""
        remainder = self.generate_mojo_remainder(BinaryOpNode(left, "%", right))
        if remainder is not None:
            return remainder
        # Two literals, or operands whose type is not known.
        self.required_math_helpers.add(REMAINDER_HELPER)
        operands = [self.generate_expression(side) for side in (left, right)]
        if is_literal(left):
            operands[0] = f"Float32({operands[0]})"
        return f"{REMAINDER_HELPER}({', '.join(operands)})"

    def mojo_compound_assignment(self, target, left, op, right):
        """``left op right`` of a scalar or a vector, or for ``%=`` the assignment of the helper's result."""
        if op == "%=" and self.mojo_remainder_dtype(target, target) is not None:
            self.required_math_helpers.add(REMAINDER_HELPER)
            value = f"{REMAINDER_HELPER}({left}, {right})"
            return f"{left} = {value}"
        return f"{left} {op} {right}"
