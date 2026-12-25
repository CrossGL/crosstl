"""Array parameters that may be null.

A parameter ``int index[3]`` is a pointer in C++ ([dcl.fct]/5). The importer keeps the array where it can, since most
targets pass arrays and not pointers. A function that compares the parameter with ``nullptr``, or is called with
``nullptr`` for it, needs the pointer::

    void locate(int index[3], uint tid) { if (index != nullptr) { index[0] = tid; } }
    locate(nullptr, tid);

Such a parameter becomes ``thread int* index``, and so does the array parameter of a function it is passed on to.
"""

from __future__ import annotations

from typing import Any, Iterator

from ..common_ast import (
    BinaryOpNode,
    FunctionCallNode,
    UnaryOpNode,
    VariableNode,
)
from .external_functions import iterate_nodes

__all__ = ["declare_null_array_parameters"]

_NULL = frozenset({"nullptr", "NULL"})
_ADDRESS_SPACES = frozenset({"device", "constant", "thread", "threadgroup"})


def _name(node: Any) -> str | None:
    return node if isinstance(node, str) else getattr(node, "name", None)


def _is_array_parameter(parameter: Any) -> bool:
    return (
        isinstance(parameter, VariableNode)
        and len(parameter.array_sizes or []) == 1
        and not str(parameter.vtype).rstrip().endswith(("&", "*"))
        and not parameter.attributes
    )


def _compared_names(function: Any) -> Iterator[str | None]:
    """The names that ``function`` tests for null."""
    for node in iterate_nodes(function.body):
        if isinstance(node, BinaryOpNode) and node.op in ("==", "!="):
            if _name(node.right) in _NULL:
                yield _name(node.left)
            elif _name(node.left) in _NULL:
                yield _name(node.right)
        elif isinstance(node, UnaryOpNode) and node.op == "!":
            yield _name(node.operand)


def declare_null_array_parameters(functions: list[Any]) -> None:
    """Make pointers of the array parameters of ``functions`` that can be null."""
    arrays: dict[tuple[str, int, int], list[VariableNode]] = {}
    pending: list[tuple[str, int, int]] = []
    passed: dict[tuple[str, int, int], list[tuple[str, int, int]]] = {}
    for function in functions:
        parameters = getattr(function, "params", None) or []
        for index, parameter in enumerate(parameters):
            if _is_array_parameter(parameter):
                key = (function.name, len(parameters), index)
                arrays.setdefault(key, []).append(parameter)
    if not arrays:
        return
    for function in functions:
        parameters = getattr(function, "params", None) or []
        own = {
            parameter.name: (function.name, len(parameters), index)
            for index, parameter in enumerate(parameters)
            if _is_array_parameter(parameter)
        }
        if own:
            pending.extend(
                own[name] for name in _compared_names(function) if name in own
            )
        for call in iterate_nodes(function.body):
            if not isinstance(call, FunctionCallNode):
                continue
            for index, argument in enumerate(call.args):
                key = (str(_name(call)), len(call.args), index)
                if key not in arrays:
                    continue
                name = _name(argument)
                if name in _NULL:
                    pending.append(key)
                elif name in own:
                    passed.setdefault(own[name], []).append(key)
    done = set()
    while pending:
        key = pending.pop()
        if key in done:
            continue
        done.add(key)
        pending.extend(passed.get(key, ()))
        for parameter in arrays[key]:
            _point(parameter)


def _point(parameter: VariableNode) -> None:
    parameter.vtype = f"{parameter.vtype}*"
    parameter.array_sizes = []
    if not _ADDRESS_SPACES.intersection(parameter.qualifiers or []):
        parameter.qualifiers = [*(parameter.qualifiers or []), "thread"]
    parameter.pointee_qualifiers = list(parameter.qualifiers)
