"""The order in which the source language evaluates the parts of an assignment.

DXC and C++17 [expr.ass]/1 evaluate the value of ``b[i].yx = e`` before the target, so a call in ``e`` that changes
``i`` selects the element. glslang and Slang load ``i`` before they evaluate ``e``, and WGSL evaluates left to right.

``b[i].yx += e`` also reads the old value of the target. DXC and glslang read it after ``e``. WGSL (section 9.2.4)
reads it before ``e``, and Slang does so for a swizzle, which it copies into a temporary for the operator.

A generator that writes an assignment in several steps orders them with :func:`assignment_order`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "VALUE_WRITES_TARGET",
    "WHOLE_SWIZZLE",
    "AssignmentOrder",
    "assignment_order",
    "mark_assignment_order",
    "source_assignment_order",
]

# On an assignment: its value can write a variable that the target reads.
VALUE_WRITES_TARGET = "cgl_value_writes_target"
# On a target: it was written as a swizzle that names the whole vector, such as ``v.xy`` for a two-component ``v``.
WHOLE_SWIZZLE = "cgl_whole_swizzle"
_SOURCE = "cgl_assignment_order_source"


@dataclass(frozen=True)
class AssignmentOrder:
    """``target_first``: the indices of the target are evaluated before the value. ``read_first``: a compound
    assignment reads the old value of the target before the value. ``swizzle_read_first``: it does so for a swizzle.
    ``last_subscript_first`` and ``rows_first`` are about the subscripts of a place, see :mod:`.subscript_order`.
    """

    target_first: bool = False
    read_first: bool = False
    swizzle_read_first: bool = False
    last_subscript_first: bool = False
    rows_first: bool = False


_VALUE_FIRST = AssignmentOrder()
_ORDERS = {
    "directx": AssignmentOrder(last_subscript_first=True, rows_first=True),
    "opengl": AssignmentOrder(target_first=True),
    "slang": AssignmentOrder(
        target_first=True, swizzle_read_first=True, rows_first=True
    ),
    "wgsl": AssignmentOrder(target_first=True, read_first=True),
}


def mark_assignment_order(program, source) -> None:
    """Record on ``program`` the ``source`` language when its order is not the one of C++17."""
    if source in _ORDERS:
        program.annotations[_SOURCE] = source


def assignment_order(program) -> AssignmentOrder:
    """The order in which the assignments of ``program`` are evaluated."""
    return source_assignment_order(getattr(program, "annotations", {}).get(_SOURCE))


def source_assignment_order(source) -> AssignmentOrder:
    """The order in which the language ``source`` evaluates an assignment."""
    return _ORDERS.get(source, _VALUE_FIRST)
