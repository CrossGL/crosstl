"""Which side of an assignment the source language evaluates first.

DXC and C++17 [expr.ass]/1 evaluate the value of ``b[i].yx = e`` before the target, so a call in ``e`` that changes
``i`` selects the element. glslang and Slang load ``i`` before they evaluate ``e``, and WGSL evaluates left to right. A
generator that writes an assignment in several steps orders them with :func:`evaluates_target_first`.
"""

from __future__ import annotations

__all__ = ["evaluates_target_first", "mark_assignment_order"]

_TARGET_FIRST = "cgl_assignment_target_first"
_TARGET_FIRST_SOURCES = frozenset({"opengl", "slang", "wgsl"})


def mark_assignment_order(program, source) -> None:
    """Record on ``program`` that its ``source`` language evaluates the target of an assignment first."""
    if source in _TARGET_FIRST_SOURCES:
        program.annotations[_TARGET_FIRST] = True


def evaluates_target_first(program) -> bool:
    """Whether the target of an assignment in ``program`` is evaluated before its value."""
    return bool(getattr(program, "annotations", {}).get(_TARGET_FIRST))
