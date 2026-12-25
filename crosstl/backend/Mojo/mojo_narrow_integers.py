"""Arithmetic of Mojo's 8- and 16-bit integers, which wraps at the width of the operands.

``x * y`` of two ``Int8`` values is an ``Int8`` in Mojo. CrossGL follows C, which computes it as an ``int``
(C17 section 6.3.1.1), so ``Float32(x * y)`` would see the product before it wraps. The result is converted back to
the operands' type.
"""

from __future__ import annotations

from .mojo_value_types import scalar_and_width

__all__ = ["wrapped_narrow_result"]

_NARROW = frozenset({"int8_t", "uint8_t", "int16_t", "uint16_t"})
_LEAVES_THE_RANGE = frozenset({"+", "-", "*", "<<", "~"})


def wrapped_narrow_result(converter, node, text):
    """``text``, the CrossGL form of the operation ``node``, converted to the narrow type its operands have."""
    if node.op not in _LEAVES_THE_RANGE or not converter.pointer_kernel_program:
        return text
    shape = scalar_and_width(converter.expression_type(node))
    if shape is None or shape[0] not in _NARROW or shape[1] != 1:
        return text
    return f"{shape[0]}{text}"
