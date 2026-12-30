"""The element a C pointer argument points at, which CrossGL names in the pointer's place.

C's atomic functions take the address of their target, ``atomicAdd(hist + bin, 1)`` in CUDA and
``atomic_inc(counter)`` in OpenCL C, while CrossGL's name the target itself, ``atomicAdd(hist[bin], 1)``.
"""

from __future__ import annotations

from .common_ast import ArrayAccessNode, BinaryOpNode, CastNode, UnaryOpNode

__all__ = ["pointed_element"]


def pointed_element(pointer, pointee):
    """The node of the value that the expression ``pointer`` points at.

    ``pointee(node)`` is the unqualified type an expression of pointer or array type points at, or ``None`` where it is
    not known: ``1 + p`` moves the operand that has one, and a cast that only changes a pointer's qualifiers is dropped.
    """
    if isinstance(pointer, UnaryOpNode) and pointer.op == "&":
        return pointer.operand
    base, offset = _moved(pointer, pointee)
    if base is not pointer and isinstance(base, UnaryOpNode) and base.op == "&":
        if offset is None:
            return base.operand
        # ``&a[i] + n`` is ``&a[i + n]``.
        if isinstance(base.operand, ArrayAccessNode):
            element = base.operand
            return ArrayAccessNode(element.array, _sum(element.index, "+", offset))
    return ArrayAccessNode(base, "0" if offset is None else offset)


def _moved(pointer, pointee):
    """``(base, offset)`` of ``pointer``, the offset ``None`` when it is the base itself."""
    if isinstance(pointer, CastNode):
        source = pointee(pointer.expression)
        if source is not None and source == pointee(pointer):
            return _moved(pointer.expression, pointee)
        return pointer, None
    if not isinstance(pointer, BinaryOpNode) or pointer.op not in ("+", "-"):
        return pointer, None
    left, right = pointer.left, pointer.right
    if pointer.op == "+" and pointee(right) is not None and pointee(left) is None:
        left, right = right, left
    base, offset = _moved(left, pointee)
    return base, _sum(offset, pointer.op, right)


def _sum(offset, op, step):
    if offset is None:
        return step if op == "+" else UnaryOpNode("-", step)
    return offset if step is None else BinaryOpNode(offset, op, step)
