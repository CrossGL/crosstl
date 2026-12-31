"""The names an expression reads and writes.

A generator or a pass that evaluates a part of an expression in a statement of its own must keep the order of what the
other parts read and write. :class:`ExpressionEffects` answers with the functions that the expression calls counted in.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions
from .reference_call_order import FunctionWrites
from .rewrite import iter_subtree_nodes

__all__ = ["ExpressionEffects", "LazyExpressionEffects"]


class ExpressionEffects:
    """The names an expression reads and writes, with those that the functions it calls read and write."""

    def __init__(self, program):
        self.functions = FunctionWrites(program)
        self.groups = {}
        for function in iter_functions(program):
            if getattr(function, "body", None) is not None:
                self.groups.setdefault(function.name, []).append(function)
        self.known = {}

    def of(self, expression):
        reads, callees = set(), set()
        writes = {
            write.name
            for write in self.functions.writes(expression, reads=reads, callees=callees)
        }
        # Look up only the callees in this expression. Building a set of every
        # overload group per subscript is expensive in libraries of kernels.
        for name in callees:
            if name not in self.groups:
                continue
            called = self._of_function(name)
            reads |= called[0]
            writes |= called[1]
        return reads, writes - {None}

    def _of_function(self, name):
        """The names of module scope that the functions called ``name`` read and write."""
        if name not in self.known:
            # A function that calls itself adds nothing here that its own body does not have.
            self.known[name] = set(), set()
            reads, writes = set(), set()
            for function in self.groups[name]:
                body = function.body
                roots = body if isinstance(body, list) else [body]
                own = {item.name for item in function.parameters or []}
                for root in roots:
                    own.update(
                        node.name
                        for node in iter_subtree_nodes(root)
                        if isinstance(node, A.VariableNode)
                    )
                for root in roots:
                    found = self.of(root)
                    reads |= found[0] - own
                    writes |= found[1] - own
            self.known[name] = reads, writes
        return self.known[name]


class LazyExpressionEffects:
    """:class:`ExpressionEffects` of a program that is read when the first question comes."""

    def __init__(self, program):
        self.program = program
        self.effects = None

    def of(self, expression):
        if self.effects is None:
            self.effects = ExpressionEffects(self.program)
        return self.effects.of(expression)
