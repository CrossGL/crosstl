"""Locals of an entry point that its functions read by name.

GLSL's functions read the inputs of a shader as global variables, and CrossGL keeps them so, ``input.uv`` in a function
without a parameter ``input``. The generators pass such a function the entry point's parameter. A pass that puts a local
in the place of the parameter calls :func:`pass_local`, which passes that one.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .written_stage_inputs import _declared_names, _walk

__all__ = ["pass_local"]


def pass_local(entry, functions, name, declared) -> None:
    """Give those of ``functions`` that read the local ``name`` of ``entry``, or call one that does, its value."""
    functions = [f for f in functions if f is not entry and f.body is not None]
    readers = {
        id(function): function
        for function in functions
        if name not in _declared_names(function)
        and any(
            isinstance(node, A.IdentifierNode) and node.name == name
            for node in _walk(function.body)
        )
    }
    found = bool(readers)
    while found:
        names = {function.name for function in readers.values()}
        found = [
            function
            for function in functions
            if id(function) not in readers
            and name not in _declared_names(function)
            and names & {call_name(node) for node in _calls(function)}
        ]
        readers.update((id(function), function) for function in found)
    counts = {}
    for function in readers.values():
        counts.setdefault(function.name, set()).add(len(function.parameters or []))
    for caller in [entry, *readers.values()]:
        for node in _calls(caller):
            if len(node.arguments or []) in counts.get(call_name(node), ()):
                node.arguments = [*(node.arguments or []), A.IdentifierNode(name)]
                node.args = node.arguments
    for function in readers.values():
        function.parameters = [
            *(function.parameters or []),
            A.ParameterNode(name, declared),
        ]
        if hasattr(function, "params"):
            function.params = function.parameters


def _calls(function):
    return [n for n in _walk(function.body) if isinstance(n, A.FunctionCallNode)]
