"""``return f();`` in a function without a result, for targets whose ``return`` takes no call of such a function.

C++ and MSL let a void function return a call of another one. WGSL refuses it (WGSL section 9.4.10, "Return
Statement"), and so does C (C99 section 6.8.6.4), whose rules OpenCL C keeps. There :func:`split_void_returns` calls
the function first and returns behind it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["split_void_returns"]

TARGETS = frozenset({"opencl", "wgsl"})


def _split(statement):
    """The statements that ``statement`` becomes, or ``None`` if it stays."""
    if not isinstance(statement, A.ReturnNode) or not isinstance(
        statement.value, A.FunctionCallNode
    ):
        return None
    location = getattr(statement, "source_location", None)
    call = A.ExpressionStatementNode(statement.value, source_location=location)
    return [call, A.ReturnNode(None, source_location=location)]


def split_void_returns(program, target) -> None:
    """Write ``return f();`` as ``f(); return;`` in the void functions of ``program``."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    for function in iter_functions(program):
        if getattr(function.return_type, "name", None) != "void":
            continue
        pending = [function.body]
        while pending:
            node = pending.pop()
            if isinstance(node, A.BlockNode):
                node.statements = [
                    part
                    for statement in node.statements
                    for part in _split(statement) or [statement]
                ]
            for field, key in child_slot_list(node) if node is not None else ():
                child = get_child(node, field, key)
                parts = _split(child)
                if parts is not None:
                    child = A.BlockNode(parts)
                    set_child(node, field, key, child)
                pending.append(child)
