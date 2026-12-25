"""Module-scope ``bfloat16`` constants for the SPIR-V generator.

SPIR-V output keeps a ``bfloat16`` as the 16 bits of its value, and converts to it with integer instructions. Module
scope holds constant instructions only, so a conversion of a constant, such as ``bfloat(16842753u)``, is evaluated
here. An integer is rounded to ``bfloat16`` once, to nearest with ties to even: rounding it to ``float`` first can
turn a value just above a tie into the tie.
"""

from __future__ import annotations

from ..ast import CastNode, FunctionCallNode
from .array_utils import evaluate_literal_int_expression
from .spirv_exact_lookups import spirv_scalar_key

__all__ = ["bfloat16_constant_bits"]

_PRECISION = 8


def _nearest(value):
    """The integer ``value`` rounded to the eight significant bits of ``bfloat16``."""
    magnitude = abs(value)
    dropped = max(magnitude.bit_length() - _PRECISION, 0)
    unit = 1 << dropped
    kept, rest = divmod(magnitude, unit)
    if 2 * rest > unit or (2 * rest == unit and kept & 1):
        kept += 1
    return -(kept * unit) if value < 0 else kept * unit


def _conversion_operand(generator, expr):
    """The operand of a one-argument conversion to ``bfloat16``, or None."""
    if isinstance(expr, CastNode):
        name = generator.type_name_from_value(expr.target_type)
        operand = expr.expression
    elif isinstance(expr, FunctionCallNode) and len(expr.args) == 1:
        name = getattr(expr.function, "name", expr.function)
        operand = expr.args[0]
    else:
        return None
    bfloat16 = generator.BFLOAT16_TYPE_NAME
    if spirv_scalar_key(str(name), bfloat16) != bfloat16:
        return None
    return operand


def bfloat16_constant_bits(generator, expr, target_type):
    """The bits of the module-scope ``bfloat16`` constant ``expr``, or None when it is not one."""
    if (
        target_type is None
        or generator.normalize_primitive_name(target_type.type.base_type)
        != generator.BFLOAT16_TYPE_NAME
    ):
        return None
    operand = _conversion_operand(generator, expr)
    if operand is None:
        return None
    while (nested := _conversion_operand(generator, operand)) is not None:
        operand = nested
    value = evaluate_literal_int_expression(
        operand, generator.active_literal_int_constants()
    )
    if value is not None:
        return generator.bfloat16_bits_for_float(float(_nearest(value)))
    value = generator.evaluate_literal_float_expression(operand)
    return None if value is None else generator.bfloat16_bits_for_float(value)
