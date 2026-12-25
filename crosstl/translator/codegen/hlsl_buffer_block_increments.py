"""HLSL ``++`` and ``--`` of elements of GLSL buffer blocks.

The DirectX generator holds a GLSL buffer block as a ``RWByteAddressBuffer``, so an element of it is read through
``Load`` and written through ``Store``; the element is no l-value. ``counter++`` became ``b0.Load(0)++`` and
``values[i]--`` became ``asfloat(b1.Load((i * 4)))--``, which DXC rejects ("expression is not assignable").

:func:`hlsl_buffer_block_increment` writes an increment or decrement whose value is discarded as the compound
assignment ``+= 1`` or ``-= 1``, which the generator's buffer block store lowers to a load, an addition and a
store. That store writes the element's offset twice, so an operand with a side effect is refused. So is an
increment that is not a statement of its own, such as one whose value is used, which a store cannot yield.
"""

from __future__ import annotations

import copy

from ..ast import AssignmentNode, LiteralNode, PrimitiveType
from .buffer_block_diagnostics import BufferBlockUnsupportedError
from .hlsl_buffer_block_reference_arguments import hlsl_buffer_block_reference_access

__all__ = ["hlsl_buffer_block_increment", "metal_buffer_block_increment"]


def _refusal(
    detail, target="directx", storage="HLSL holds the block as a RWByteAddressBuffer"
):
    return BufferBlockUnsupportedError(
        target,
        "increment",
        f"an increment or decrement of a buffer block element {detail}; {storage}, "
        "whose elements are no l-values, so the element is loaded and stored",
    )


def metal_buffer_block_increment(codegen, operand):
    """Refuse a step of a block element that :mod:`..semantics.block_increments` left inside an expression."""
    if hlsl_buffer_block_reference_access(codegen, operand) is not None:
        raise _refusal(
            "whose value the rest of its statement could change cannot be lowered",
            "metal",
            "Metal output holds the block as bytes",
        )


def hlsl_buffer_block_increment(codegen, expr, operand, operator):
    """HLSL for ``operand++`` or ``operand--`` of a buffer block element, else ``None``."""
    if hlsl_buffer_block_reference_access(codegen, operand) is None:
        return None
    if expr is not getattr(codegen, "hlsl_statement_expression", None):
        raise _refusal("that is not a statement of its own cannot be lowered")
    if codegen.hlsl_expression_has_observable_side_effects(
        operand,
        allow_integer_constructors=True,
        allow_numeric_constructors=True,
        allow_buffer_loads=True,
    ):
        raise _refusal("whose operand has a side effect cannot be lowered")
    one = LiteralNode(1, PrimitiveType("int"))
    op = "+=" if operator == "++" else "-="
    return codegen.generate_assignment(
        AssignmentNode(copy.deepcopy(operand), one, op), statement_context=False
    )
