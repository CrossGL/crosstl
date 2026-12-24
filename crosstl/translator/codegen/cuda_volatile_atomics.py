"""CUDA and HIP atomics on ``volatile`` memory.

A CrossGL ``@volatile`` buffer, which OpenCL C kernels declare for their counters (``volatile __global int*``), is
written as a pointer to ``volatile`` memory. CUDA's and HIP's atomic functions take a pointer to plain memory, and
C++ does not drop the qualifier implicitly, so the target of an atomic call is cast. The atomic access itself is still
performed exactly once, which is what ``volatile`` asks of it.
"""

from ..ast import (
    ArrayAccessNode,
    BinaryOpNode,
    IdentifierNode,
    MemberAccessNode,
    UnaryOpNode,
)

__all__ = ["nonvolatile_atomic_pointer"]


def _reads_volatile_memory(names, expr):
    if isinstance(expr, IdentifierNode):
        return expr.name in names
    if isinstance(expr, ArrayAccessNode):
        return _reads_volatile_memory(names, expr.array_expr)
    if isinstance(expr, MemberAccessNode):
        return _reads_volatile_memory(names, expr.object_expr)
    if isinstance(expr, UnaryOpNode):
        return _reads_volatile_memory(names, expr.operand)
    if isinstance(expr, BinaryOpNode) and expr.operator in {"+", "-"}:
        return _reads_volatile_memory(names, expr.left) or _reads_volatile_memory(
            names, expr.right
        )
    return False


def nonvolatile_atomic_pointer(codegen, target_expr, target_pointer, target_type):
    """``target_pointer`` as a ``target_type*`` when ``target_expr`` is in memory declared ``volatile``."""
    if _reads_volatile_memory(codegen.volatile_memory_names, target_expr):
        return f"const_cast<{target_type}*>({target_pointer})"
    return target_pointer
