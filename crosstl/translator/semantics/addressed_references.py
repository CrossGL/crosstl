"""References that a function points into, such as ``args`` in ``((constant float*)&args)[i]``.

The CrossGL importer writes ``constant Args& args`` of a helper as an ``in`` parameter, which other passes hand on as a
value. A pointer into a value is no pointer into the memory of the caller: :func:`share_addressed_references` lets
:mod:`.memory_pointers` treat such a parameter as the memory that the call names. :func:`addressed_arguments` finds the
``constant T&`` arguments of the entry points behind such pointers (:mod:`.constant_block_pointers`).
"""

from __future__ import annotations

from .. import ast as A
from .constant_reference_layouts import (
    is_constant_reference,
    is_stage_entry,
    stage_entry_ids,
)
from .hub_types import call_name, iter_functions
from .memory_places import root_name

__all__ = ["addressed_arguments", "share_addressed_references"]

_SPACES = frozenset({"device", "constant"})


def _qualifiers(parameter):
    return {str(qualifier).lower() for qualifier in parameter.qualifiers or []}


def _is_reference(parameter):
    """Whether ``parameter`` is a reference to memory that its function only reads."""
    names = _qualifiers(parameter)
    return bool(names & _SPACES) and "in" in names


def _addressed(nodes):
    """The names of the variables that ``nodes`` point into with another type, or call a pointer of their own."""
    names = set()
    for node in nodes:
        if isinstance(node, A.PointerReinterpretNode):
            place = node.expression
            if isinstance(place, A.UnaryOpNode) and place.operator == "&":
                place = place.operand
            names.add(root_name(place))
    return names


class _Functions:
    """The functions of a program, and for each the names of the variables that it points into."""

    def __init__(self, program):
        self.functions = [
            function
            for function in iter_functions(program)
            if isinstance(getattr(function, "body", None), A.BlockNode)
        ]
        self.calls, self.addressed, self.named = {}, {}, {}
        for function in self.functions:
            nodes = list(function.body.walk())
            self.calls[id(function)] = [
                node for node in nodes if isinstance(node, A.FunctionCallNode)
            ]
            self.addressed[id(function)] = _addressed(nodes)
            self.named.setdefault(function.name, []).append(function)
        while any([self._follow(function) for function in self.functions]):
            pass

    def _follow(self, function):
        """Add what ``function`` hands to a reference that the called function points into."""
        names = self.addressed[id(function)]
        found = {
            root_name(argument)
            for call in self.calls[id(function)]
            for callee in self.named.get(call_name(call), ())
            for parameter, argument in zip(
                callee.parameters or [], call.arguments or []
            )
            if _is_reference(parameter) and parameter.name in self.addressed[id(callee)]
        }
        if found <= names:
            return False
        names |= found
        return True


def share_addressed_references(program) -> None:
    """Declare the references of helpers that a pointer of another type points into as memory of the caller."""
    if not any(isinstance(node, A.PointerReinterpretNode) for node in program.walk()):
        return
    found = _Functions(program)
    for function in found.functions:
        for parameter in function.parameters or []:
            if (
                _is_reference(parameter)
                and parameter.name in found.addressed[id(function)]
            ):
                kept = [q for q in parameter.qualifiers if str(q).lower() != "in"]
                parameter.qualifiers = ["inout", *kept]


def addressed_arguments(program) -> list:
    """The ``constant T&`` parameters of the entry points of ``program`` that a pointer of another type points into."""
    if not any(isinstance(node, A.PointerReinterpretNode) for node in program.walk()):
        return []
    found, entries = _Functions(program), stage_entry_ids(program)
    return [
        parameter
        for function in found.functions
        if is_stage_entry(function, entries)
        for parameter in function.parameters or []
        if is_constant_reference(parameter)
        and parameter.name in found.addressed[id(function)]
    ]
