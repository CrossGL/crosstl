"""Evaluate a subscript index once when the SPIR-V emitter visits an access twice.

C, GLSL, HLSL and MSL evaluate each operand of an expression once (C++ [intro.execution], GLSL 4.60
section 5.9), so the index of ``t[k--]`` decrements ``k`` once and ``t[atomicAdd(c, 1)]`` claims one
slot. Two places in the emitter look at an access before they emit it for real:

* a local declaration first asks whether its initializer aliases a resource or a storage-buffer
  element (``S s = buffer[i]`` binds ``s`` to the element instead of copying it), which builds an
  access chain for the initializer; when it does not alias, the declaration evaluates the
  initializer again as a value;
* an assignment used as a value (``a = (t[k++] = x)``) stores through its target and then reads the
  target back.

Each visit lowers the index again, so an index that writes (``++``, ``--``, an assignment, a call)
runs its side effect twice. A :class:`SubscriptIndexMemo` records the index values computed by the
first visit and hands each one back, once, to the next visit of the same index node. Indices that
can neither write nor call are lowered again as before, so their output is unchanged.

The subscripts of one access are evaluated from left to right (C++17 [expr.sub], and what the other
generators write), so ``a[n++][n]`` reads the second index after the step, and ``a[n][n++]`` the first
one before it. The emitter lowers an access from its last subscript to its base.
:func:`evaluates_in_order` therefore computes the subscripts of the base first when one of them has an
effect, and hands their values to every visit of the base until the access is emitted.

A memo is scoped to one declaration or one assignment expression and is pushed on a stack, so a
nested declaration (for example inside an inlined function body) starts with an empty memo.
"""

from contextlib import contextmanager
from functools import wraps
from typing import Dict, Iterator, List, Optional

from ..ast import ArrayAccessNode, MemberAccessNode

__all__ = [
    "SubscriptIndexMemo",
    "evaluate_subscript_index",
    "evaluates_in_order",
    "recording_subscript_indices",
    "subscript_index_scope",
]


class SubscriptIndexMemo:
    """Index values from a first visit, waiting for the second visit of the same node."""

    def __init__(self) -> None:
        self.recording = False
        self.values: Dict[int, List[object]] = {}

    def record(self, index_expr, value) -> None:
        self.values.setdefault(id(index_expr), []).append(value)

    def peek(self, index_expr) -> Optional[object]:
        pending = self.values.get(id(index_expr))
        return pending[-1] if pending else None

    def take(self, index_expr) -> Optional[object]:
        pending = self.values.get(id(index_expr))
        if not pending:
            return None
        return pending.pop(0)


def _memo_stack(generator) -> List[Optional[SubscriptIndexMemo]]:
    stack = getattr(generator, "subscript_index_memos", None)
    if stack is None:
        stack = []
        generator.subscript_index_memos = stack
    return stack


def _current_memo(generator) -> Optional[SubscriptIndexMemo]:
    stack = getattr(generator, "subscript_index_memos", None)
    return stack[-1] if stack else None


@contextmanager
def subscript_index_scope(generator) -> Iterator[SubscriptIndexMemo]:
    """Give one declaration or assignment expression its own memo."""
    memo = SubscriptIndexMemo()
    stack = _memo_stack(generator)
    stack.append(memo)
    try:
        yield memo
    finally:
        stack.pop()


@contextmanager
def recording_subscript_indices(generator) -> Iterator[None]:
    """Record the indices lowered inside the block for the next visit in the same scope."""
    memo = _current_memo(generator)
    if memo is None:
        yield
        return
    previous = memo.recording
    memo.recording = True
    try:
        yield
    finally:
        memo.recording = previous


def _base_subscripts(access) -> List[object]:
    """The indices of the accesses that ``access`` goes through, the first one first."""
    found, base = [], access.array
    while True:
        if isinstance(base, MemberAccessNode):
            base = base.object
        elif isinstance(base, ArrayAccessNode):
            found.append(base.index)
            base = base.array
        else:
            return found[::-1]


def evaluates_in_order(lower):
    """Let ``lower(generator, access)`` see the values that the subscripts of the base have before its own."""

    @wraps(lower)
    def ordered(generator, access):
        if type(access) is not ArrayAccessNode:
            return lower(generator, access)
        held = generator.held_subscript_values
        waiting = [index for index in _base_subscripts(access) if id(index) not in held]
        if not waiting or all(
            generator.side_effect_free_call_argument(index)
            for index in (*waiting, access.index)
        ):
            return lower(generator, access)
        try:
            for index in waiting:
                held[id(index)] = evaluate_subscript_index(generator, index)
            return lower(generator, access)
        finally:
            for index in waiting:
                held.pop(id(index), None)

    return ordered


def evaluate_subscript_index(generator, index_expr):
    """Lower ``index_expr``, reusing the value a recorded first visit already computed."""
    held = generator.held_subscript_values
    if held and id(index_expr) in held:
        return held[id(index_expr)]
    memo = _current_memo(generator)
    if memo is None or generator.side_effect_free_call_argument(index_expr):
        return generator.process_expression(index_expr)
    if not memo.recording:
        recorded = memo.take(index_expr)
        if recorded is not None:
            return recorded
        return generator.process_expression(index_expr)
    recorded = memo.peek(index_expr)
    if recorded is not None:
        # A second probe of the same declaration shares the first probe's value.
        return recorded
    value = generator.process_expression(index_expr)
    if value is not None:
        memo.record(index_expr, value)
    return value
