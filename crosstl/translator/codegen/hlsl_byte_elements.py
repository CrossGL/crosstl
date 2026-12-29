"""Compound assignments and steps of 8-bit elements in HLSL output, for the element types only the generator knows.

HLSL has no 8-bit type, so an element is held in 32 bits and every value stored in it is wrapped. The shared passes
write ``x[i] += e`` out as ``x[i] = uint8_t(int(x[i]) + e)`` where they know the type of ``x[i]``. Inside a generic
helper that takes ``x`` as a ``T*`` it is known once the helper is specialized, which the generator does.
"""

from __future__ import annotations

from ..arithmetic_conversions import ArithmeticScalarKind
from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    LiteralNode,
    PrimitiveType,
)
from ..semantics.rewrite import call, clone, is_pure

__all__ = ["hlsl_byte_element_update", "hlsl_stored_byte_type"]


def hlsl_byte_element_update(codegen, node, target, operator, value=None):
    """``target op= value``, or ``target++`` without a ``value``, or ``None`` where an operand cannot be repeated."""
    if not is_pure(target) or not (value is None or is_pure(value)):
        return None
    kind, _bits, width = codegen.hlsl_byte_integer_shape(
        codegen.expression_result_type(target)
    )
    signed = kind is ArithmeticScalarKind.SIGNED_INTEGER
    if width == 1:
        stored, promoted = "int8_t" if signed else "uint8_t", "int"
    else:
        stored, promoted = f"{'i' if signed else 'u'}8vec{width}", f"ivec{width}"

    def computed(symbol, operand):
        element = call(promoted, [clone(target)])
        return call(stored, [BinaryOpNode(element, symbol, operand)])

    one = LiteralNode(1, PrimitiveType("int"))
    assignment = codegen.generate_assignment(
        AssignmentNode(
            clone(target),
            computed(operator[0] if value is None else operator[:-1], value or one),
            "=",
            source_location=getattr(node, "source_location", None),
        )
    )
    if value is not None or not getattr(node, "is_postfix", False):
        return assignment
    if not assignment.startswith(f"{codegen.generate_expression(target)} = "):
        return None
    previous = computed("-" if operator == "++" else "+", one)
    return f"(({assignment}), {codegen.generate_expression(previous)})"


def hlsl_stored_byte_type(codegen, target, value, operator):
    """The 8-bit type of the buffer element that ``target = value`` stores, unless ``value`` is of it, or ``None``.

    The element is a ``uint`` or an ``int`` in HLSL, so the value has to drop its other bits.
    """
    if operator != "=" or not isinstance(target, ArrayAccessNode):
        return None
    if codegen.is_vector_value_type(codegen.expression_result_type(target.array)):
        return None  # A component of the element.
    element_type = codegen.hlsl_resource_pointer_assignment_type(
        codegen.hlsl_resource_pointer_binding(target.array)
    )
    if codegen.hlsl_byte_integer_shape(element_type) is None:
        return None
    value_type = codegen.expression_result_type(value)
    return element_type if codegen.hlsl_byte_integer_shape(value_type) is None else None
