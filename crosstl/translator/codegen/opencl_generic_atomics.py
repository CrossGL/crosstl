"""Atomic operations through an OpenCL C pointer that names no address space.

OpenCL C 1.2's functions, such as ``atomic_add``, take a ``__global`` or a ``__local`` pointer. A function that several
memories reach has a pointer into the generic address space, for which OpenCL C 2.0 added functions on atomic types
(OpenCL C 3.0 section 6.15.12). A generated helper gives them the form of the older ones.
"""

from __future__ import annotations

from .. import ast as A

__all__ = ["atomic_function", "reaches_generic_memory"]

_ORDER = "memory_order_relaxed, memory_scope_device"


def reaches_generic_memory(gen, node) -> bool:
    """Whether ``node`` names an object behind a pointer that has no address space."""
    while True:
        if isinstance(node, A.PointerAccessNode):
            return True
        if isinstance(node, A.UnaryOpNode) and node.operator == "*":
            return True
        if isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
            if gen.lvalue(node)[1].kind == "pointer":
                return True
        elif isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        else:
            return False


def atomic_function(gen, name, scalar, space) -> str:
    """``name``, a function of OpenCL C 1.2 on a ``scalar``, or the helper that stands for it in generic memory."""
    if space:
        return name
    return gen.require_built_helper(
        ("generic_atomic", name, scalar), lambda: _helper(name, scalar)
    )


def _helper(name, scalar):
    function = f"cgl_{name}_{scalar}"
    word = f"(volatile atomic_{scalar}*)object"
    head = f"{scalar} {function}(volatile {scalar}* object"
    if name == "atomic_cmpxchg":
        return function, (
            f"{head}, {scalar} compare, {scalar} desired) {{\n"
            f"    atomic_compare_exchange_strong_explicit({word}, &compare, desired, "
            f"memory_order_relaxed, {_ORDER});\n    return compare;\n}}"
        )
    operation = name.removeprefix("atomic_")
    called = "exchange" if operation == "xchg" else f"fetch_{operation}"
    return function, (
        f"{head}, {scalar} operand) {{\n"
        f"    return atomic_{called}_explicit({word}, operand, {_ORDER});\n}}"
    )
