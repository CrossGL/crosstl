"""Lanes that return before a CUDA warp vote or reduction.

``__ballot_sync``, ``__all_sync``, ``__reduce_add_sync`` and the like combine the lanes that still run (CUDA C++
Programming Guide, "Warp Vote Functions"). The emulation in :mod:`.warp` reads the workgroup slots of a whole warp,
where a lane that returned earlier left an old value. An entry point with such a return keeps a flag for each lane::

    running[gl_LocalInvocationIndex] = 1u;   barrier();        // where the entry point starts
    ... { running[gl_LocalInvocationIndex] = 0u;   return; }   // before each such return

and a vote or reduction skips the lanes whose flag is zero.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slots, get_child

__all__ = ["returns_before"]

_LOOPS = (A.ForNode, A.WhileNode, A.DoWhileNode)


def returns_before(body, is_combine, is_uniform, has_divergent_exit):
    """The ids of the returns of ``body`` that only some lanes take and that a call ``is_combine`` accepts may follow.

    ``is_uniform`` says whether an expression has one value in the workgroup, and ``has_divergent_exit``
    whether only some lanes may leave the body of a loop, or a turn of it, early.
    """
    found, waiting = set(), []

    def visit(node, divergent):
        """Visit ``node`` in source order; returns whether a call that combines lanes is in it."""
        if node is None:
            return False
        if isinstance(node, A.ReturnNode) and divergent:
            waiting.append(id(node))
        combines = is_combine(node)
        if combines:
            found.update(waiting)
        first = len(waiting)
        nested = divergent
        if isinstance(node, A.IfNode):
            conditions = [node.condition, *(node.else_if_conditions or [])]
            nested = divergent or not all(map(is_uniform, conditions))
        elif isinstance(node, _LOOPS):
            nested = (
                divergent
                or not is_uniform(node.condition)
                or has_divergent_exit(node.body)
            )
        elif isinstance(node, A.SwitchNode):
            nested = divergent or not is_uniform(node.expression)
        for field, key in child_slots(node):
            combines |= visit(get_child(node, field, key), nested)
        if combines and isinstance(node, _LOOPS):
            # The call runs again in the next turn.
            found.update(waiting[first:])
        return combines

    for statement in body if isinstance(body, list) else [body]:
        visit(statement, False)
    return found
