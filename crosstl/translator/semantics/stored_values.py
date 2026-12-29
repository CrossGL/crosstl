"""The value of a store, ``x = (o[1] = 2.0) * 3.0``, which readers write as ``x = buffer_store(o, 1, 2.0) * 3.0``.

A generator writes the call as ``o[1] = 2.0``, without the parentheses that an assignment gets inside an expression, so
HLSL and OpenGL output stored the product. SPIR-V and WGSL output gave the call no value. An assignment has the same
meaning and a value in every target, so a store whose value is used becomes one here. A store that is a statement stays
a call.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["is_used", "write_stored_values_as_assignments"]

# Where a block or a loop runs an expression only for what it does.
_EFFECT_SLOTS = frozenset({"statements", "init", "update", "body"})


def is_used(node, slot) -> bool:
    """Whether ``node`` uses the value of the expression in ``slot``."""
    return not (isinstance(node, A.ExpressionStatementNode) or slot in _EFFECT_SLOTS)


def _is_store(node):
    return (
        isinstance(node, A.FunctionCallNode)
        and call_name(node) == "buffer_store"
        and len(node.arguments or []) == 3
    )


def write_stored_values_as_assignments(program) -> int:
    """Write each ``buffer_store(b, i, v)`` whose value is used as ``b[i] = v``; returns how many."""
    if any(
        getattr(function, "name", None) == "buffer_store"
        for function in getattr(program, "functions", None) or []
    ):
        return 0
    count = 0
    pending = [program]
    while pending:
        node = pending.pop()
        for slot, key in child_slot_list(node):
            child = get_child(node, slot, key)
            if not isinstance(child, A.ASTNode):
                continue
            if _is_store(child) and is_used(node, slot):
                buffer, index, value = child.arguments
                child = A.AssignmentNode(A.ArrayAccessNode(buffer, index), value)
                set_child(node, slot, key, child)
                count += 1
            pending.append(child)
    return count
