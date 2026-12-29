"""The texture parameters of a Metal program, each with the parameters it is passed to."""

from __future__ import annotations

import re
from typing import Any

from ..common_ast import ArrayAccessNode, FunctionCallNode, VariableNode
from .array_pointers import _nodes

__all__ = ["TextureParameters", "root_variable"]

_TEXTURE = re.compile(r"\b(?:texture|depth)(?:\d|cube|_buffer)\w*\s*<")


def root_variable(node: Any) -> Any:
    """The variable that ``node``, a texture or an element of an array of them, belongs to, or ``None``."""
    while isinstance(node, ArrayAccessNode):
        node = node.array
    return node if isinstance(node, VariableNode) else None


class TextureParameters:
    """The parameters of the functions of ``ast`` that are textures or arrays of them, keyed by function and name.

    ``of`` maps each key to its declaration and ``passed`` holds the ids of the variables that stand for a texture in a
    call of a function of the program.
    """

    def __init__(self, ast: Any) -> None:
        self.functions = [
            function
            for function in getattr(ast, "functions", None) or []
            if getattr(function, "body", None)
        ]
        self.of = {
            (id(function), parameter.name): parameter
            for function in self.functions
            for parameter in getattr(function, "params", None) or []
            if _TEXTURE.search(str(getattr(parameter, "vtype", "") or ""))
        }
        self.passed = set()
        self._links = []
        if self.of:
            self._link()

    def _link(self):
        by_name = {}
        for function in self.functions:
            by_name.setdefault(_plain(function.name), []).append(function)
        for function in self.functions:
            for call in self.nodes(function):
                if not isinstance(call, FunctionCallNode):
                    continue
                for callee in by_name.get(_plain(call.name), ()):
                    for argument, parameter in zip(call.args, callee.params or []):
                        variable = root_variable(argument)
                        given = (id(function), getattr(variable, "name", None))
                        taken = (id(callee), parameter.name)
                        if given in self.of and taken in self.of:
                            self.passed.add(id(variable))
                            self._links.append((given, taken))

    def nodes(self, function: Any) -> Any:
        """Every node of the body of ``function``."""
        return _nodes(function.body)

    def spread(self, keys: set[tuple[int, str]]) -> set[tuple[int, str]]:
        """``keys`` with the parameters they are passed to and those that are passed to them."""
        reached = keys & self.of.keys()
        grown = True
        while grown:
            grown = False
            for link in self._links:
                if (link[0] in reached) != (link[1] in reached):
                    reached.update(link)
                    grown = True
        return reached


def _plain(name):
    return str(getattr(name, "name", name)).split("::")[-1]
