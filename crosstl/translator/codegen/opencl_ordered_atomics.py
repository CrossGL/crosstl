"""Keep C11 atomic operations and work-item fences on OpenCL C round trips.

OpenCL C 6.15.12 specifies sequential consistency for the default operations.
atomic_init instead initializes the object without an atomic store.
"""

from .. import ast as A
from ..semantics.opencl_intrinsics import (
    DEFAULT_ATOMICS,
    FENCE_FLAGS,
    MEMORY_ORDERS,
    MEMORY_SCOPES,
)
from .opencl_refusals import refuse
from .opencl_types import BOOL, INT, CLType, spell


def lower_default_atomic(gen, name, arguments):
    operation = name.removeprefix("opencl_")
    arity = DEFAULT_ATOMICS[operation]
    if len(arguments) != arity:
        refuse(f"function: {name} takes {arity} arguments, not {len(arguments)}")
    target, t, space = gen.lvalue(arguments[0])
    if space not in ("__global", "__local"):
        refuse(f"function: {name} requires a buffer or workgroup variable")
    flag = operation.startswith("atomic_flag_")
    fetch = operation.startswith("atomic_fetch_")
    if flag:
        if t != INT:
            refuse(f"function: {name} requires an int for atomic_flag")
        object_type = "atomic_flag"
    else:
        integer = t.is_integer and t.value.bits in (32, 64)
        floating = not fetch and t.is_float and t.value.bits == 32
        if not (t.is_scalar and (integer or floating)):
            refuse(f"function: {name} has no atomic overload for this type")
        object_type = "atomic_" + spell(t)
    values = [f"(volatile {space} {object_type}*)&{target}"]
    if arity == 3:
        expected, expected_type, expected_space = gen.lvalue(arguments[1])
        if expected_type != t or expected_space:
            refuse(
                f"function: {name} requires a private expected value of the same type"
            )
        values.append(f"&{expected}")
    if arity >= 2:
        values.append(gen.typed(arguments[-1], t))
    result = t
    if operation in {"atomic_store", "atomic_init", "atomic_flag_clear"}:
        result = CLType("void")
    elif arity == 3 or flag:
        result = BOOL
    return f"{operation}({', '.join(values)})", result


def _constant(gen, node, allowed, kind):
    if (
        isinstance(node, A.IdentifierNode)
        and node.name in allowed
        and gen.lookup(node.name) is None
    ):
        return node.name
    refuse(f"function: atomic_work_item_fence requires a named {kind}")


def _fence_flags(gen, node):
    if isinstance(node, A.BinaryOpNode) and node.operator == "|":
        return _fence_flags(gen, node.left) + _fence_flags(gen, node.right)
    return [_constant(gen, node, FENCE_FLAGS, "memory flag")]


def lower_fence(gen, arguments):
    """OpenCL C 6.15.12.5. Preserve the mask, order and scope even when no readback can observe them."""
    if len(arguments) != 3:
        refuse("function: atomic_work_item_fence takes 3 arguments")
    flags = _fence_flags(gen, arguments[0])
    order = _constant(gen, arguments[1], MEMORY_ORDERS, "memory order")
    scope = _constant(gen, arguments[2], MEMORY_SCOPES, "memory scope")
    if scope == "memory_scope_work_item" and set(flags) != {"CLK_IMAGE_MEM_FENCE"}:
        refuse("function: work-item scope is defined only for an image fence")
    return f"atomic_work_item_fence({' | '.join(flags)}, {order}, {scope})", CLType(
        "void"
    )
