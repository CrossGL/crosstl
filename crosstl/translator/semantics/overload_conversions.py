"""Calls that convert an argument to find an overload of a function the program declares.

CrossGL chooses among functions of one name as GLSL does (GLSL 4.60 section 6.1): without one that takes the exact types
of the arguments, the one is called whose conversions are the nearest. With ``float over(float)`` and ``float
over(vec2)``, ``over(1)`` calls the first function and ``over(ivec2(1, 2))`` the second. The target languages choose by
rules of their own, and WGSL has no overloads and no conversions, so its output took the first function of the name.
A small integer without a sign becomes an ``int`` before a ``uint``, as in C++ and MSL. For Slang input the ``uint``
comes first, and a ``uint`` becomes an ``int`` before a ``float``.

:func:`convert_overloaded_arguments` writes the conversion out, ``over(vec2(ivec2(1, 2)))``. A call whose arguments have
no known type, or that fits several functions equally well, stays as it is.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import HubType, call_name
from .lane_reads import type_spelling
from .narrow import PROMOTING_SOURCES
from .overloaded_functions import _argument_type, _overloads, _signature
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["convert_overloaded_arguments"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl"})
_WRITTEN = frozenset({"out", "inout"})


def convert_overloaded_arguments(program, target, source="") -> int:
    """Convert the arguments of calls that only fit an overload through conversions; returns how many calls changed."""
    if str(target or "").lower() in _KEEPING_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    walker = _OverloadedCalls(program, str(source or "").lower())
    if walker.shared or any(walker.local.values()):
        walker.run_program()
    return walker.converted


class _OverloadedCalls(ScopedWalker):
    infers_locals = True

    def __init__(self, program, source):
        super().__init__(program)
        self.source = source
        self.shared = _overloads(program.functions or [])
        self.local = {
            id(stage): _overloads(getattr(stage, "local_functions", None) or [])
            for stage in (getattr(program, "stages", None) or {}).values()
        }
        self.groups = {}
        self.converted = 0

    def run(self, function, stage):
        self.groups = {**self.shared, **self.local.get(id(stage), {})}
        if self.groups:
            super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        group = self.groups.get(call_name(node))
        arguments = node.arguments or []
        if not group or not arguments:
            return
        given = [_argument_type(argument, self.scope) for argument in arguments]
        if None in given:
            return
        chosen = _nearest(given, group, self.source)
        if chosen is None:
            return
        conversions = {
            index: type_spelling(wanted)
            for index, wanted in enumerate(_signature(chosen))
            if given[index] != wanted
        }
        if None in conversions.values():
            return
        for index, constructor in conversions.items():
            # ``arguments`` and its ``args`` alias share one list.
            arguments[index] = call(constructor, [arguments[index]])
        self.converted += 1


def _nearest(given, group, source):
    """The function of ``group`` that a call with arguments of the types ``given`` reaches by converting some."""
    ranked = {}
    for function in group:
        types = _signature(function)
        if len(types) != len(given):
            continue
        if list(types) == given:
            return None
        ranks = [
            _rank(found, wanted, parameter, source)
            for found, wanted, parameter in zip(given, types, function.parameters)
        ]
        if None not in ranks:
            ranked.setdefault(types, (ranks, function))
    best = [
        function
        for ranks, function in ranked.values()
        if all(
            all(mine <= theirs for mine, theirs in zip(ranks, other))
            for other, _function in ranked.values()
        )
    ]
    return best[0] if len(best) == 1 else None


def _rank(found, wanted, parameter, source=""):
    """How far the conversion of ``found`` to ``wanted`` is, or ``None`` where CrossGL makes none.

    An integer rather stays an integer than becomes a float. In C++ a narrow unsigned one becomes an ``int``.
    """
    if found == wanted:
        return 0
    if not isinstance(found, HubType):
        return None
    if not isinstance(wanted, HubType):
        # ``bfloat16`` is no type of the hub: an integer converts to it as to ``float``.
        scalar = found.lanes == 1 and found.kind in ("i", "u")
        return 3 if scalar and str(wanted) == "bfloat16" else None
    written = _WRITTEN & {str(q).lower() for q in parameter.qualifiers or []}
    if written or found.lanes != wanted.lanes or "b" in (found.kind, wanted.kind):
        return None
    if found.kind == "f":
        return 1 if wanted.kind == "f" and wanted.bits > found.bits else None
    if wanted.kind == "f":
        # An integer becomes a float rather than a double.
        return 3 if wanted.bits <= 32 else 4
    if wanted.bits < found.bits:
        return None
    if source == "slang" and found.kind == "u":
        # Slang keeps an unsigned argument unsigned where it can, but
        # still prefers an int of the same width to a floating point type.
        if wanted.kind == "i" and found.bits == wanted.bits:
            return 2.5
        return 1 if found.bits < 32 and (wanted.kind, wanted.bits) == ("u", 32) else 2
    first = found.bits < 32 and wanted.kind == "i" and wanted.bits == 32
    if (found.kind, wanted.kind) == ("u", "i"):
        return 1 if first and source in PROMOTING_SOURCES else None
    return 1 if first else 2
