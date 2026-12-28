"""The order in which the source language evaluates the parts of an assignment.

DXC and C++17 [expr.ass]/1 evaluate the value of ``b[i].yx = e`` before the target, so a call in ``e`` that changes
``i`` selects the element. glslang and Slang load ``i`` before they evaluate ``e``, and WGSL evaluates left to right.

``b[i].yx += e`` also reads the old value of the target. DXC and glslang read it after ``e``. WGSL (section 9.2.4)
reads it before ``e``, and Slang does so for a swizzle, which it copies into a temporary for the operator.

A generator that writes an assignment in several steps orders them with :func:`assignment_order`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["AssignmentOrder", "assignment_order", "mark_assignment_order"]

_SOURCE = "cgl_assignment_order_source"


@dataclass(frozen=True)
class AssignmentOrder:
    """``target_first``: the indices of the target are evaluated before the value. ``swizzle_read_first``: a
    compound assignment to a swizzle reads the old components before the value."""

    target_first: bool = False
    swizzle_read_first: bool = False


_VALUE_FIRST = AssignmentOrder()
_ORDERS = {
    "opengl": AssignmentOrder(target_first=True),
    "slang": AssignmentOrder(target_first=True, swizzle_read_first=True),
    "wgsl": AssignmentOrder(target_first=True, swizzle_read_first=True),
}


def mark_assignment_order(program, source) -> None:
    """Record on ``program`` the ``source`` language when its order is not the one of C++."""
    if source in _ORDERS:
        program.annotations[_SOURCE] = source


def assignment_order(program) -> AssignmentOrder:
    """The order in which the assignments of ``program`` are evaluated."""
    source = getattr(program, "annotations", {}).get(_SOURCE)
    return _ORDERS.get(source, _VALUE_FIRST)
