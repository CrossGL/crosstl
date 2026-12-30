"""A walk of a program that knows the values of its named constants.

``const uint MASK = ~0u;`` has a value wherever ``MASK`` names it, at module scope and in a function. A pass that
computes constant expressions subclasses :class:`ConstantWalker`, says in ``value`` what an expression evaluates to,
and gets the value of a name from :meth:`ConstantWalker.named`.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import iter_subtree_nodes
from .scoped_walk import ScopedWalker

__all__ = ["ConstantWalker", "constant_initializer"]

_CONSTANT = frozenset({"const", "constexpr", "constant"})


def constant_initializer(declaration):
    """The initializer of a declaration whose value nothing can change or choose, else ``None``."""
    if getattr(declaration, "attributes", None):
        # A specialization constant, which the host sets.
        return None
    if isinstance(declaration, A.VariableNode):
        qualifiers = {str(q).lower() for q in declaration.qualifiers or []}
        value = declaration.initial_value if qualifiers & _CONSTANT else None
    else:
        value = getattr(declaration, "value", None)
    return value if isinstance(value, A.ASTNode) else None


class ConstantWalker(ScopedWalker):
    """Visits the module's constants, its variables, and then the functions; constants after the ones they read."""

    def __init__(self, program):
        super().__init__(program)
        self.changed = 0
        self.module_constants = [
            constant
            for field in ("constants", "global_variables")
            for constant in getattr(program, field, None) or []
            if getattr(constant, "name", None)
            and constant_initializer(constant) is not None
        ]
        self._waiting = {constant.name: constant for constant in self.module_constants}
        # A name and the type it is declared with, which tells declarations of one name apart, to its value.
        self._values = {}

    def value(self, node):
        """What the expression ``node`` evaluates to, else ``None``. Each subclass knows its own expressions."""
        return None

    def constant_value(self, declared, value):
        """What a constant of the type ``declared`` has for a value, given the one of its initializer."""
        return value

    def named(self, node):
        """The value of the constant that the identifier ``node`` names, else ``None``."""
        declared = self.scope.lookup(node.name)
        if declared is None:
            return None
        return self._values.get((node.name, id(declared)), (None, None))[1]

    def _record(self, declaration, found):
        declared = self.scope.lookup(declaration.name)
        if declared is not None and found is not None:
            found = self.constant_value(declared, found)
        self._values[declaration.name, id(declared)] = declared, found

    def settle(self, name):
        """Visits the module constant ``name`` after the ones it reads, and records its value."""
        constant = self._waiting.pop(name, None)
        if constant is None:
            return
        for node in iter_subtree_nodes(constant_initializer(constant)):
            if isinstance(node, A.IdentifierNode):
                self.settle(node.name)
        self._walk(constant)
        if not isinstance(constant, A.VariableNode):
            self._record(constant, self.value(constant_initializer(constant)))

    def run_program(self):
        for constant in self.module_constants:
            self.settle(constant.name)
        for variable in getattr(self.program, "global_variables", None) or []:
            if (
                isinstance(variable, A.VariableNode)
                and isinstance(variable.initial_value, A.ASTNode)
                and constant_initializer(variable) is None
            ):
                self._walk(variable)
        super().run_program()

    def declare(self, node):
        value = constant_initializer(node)
        found = None if value is None else self.value(value)
        super().declare(node)
        self._record(node, found)
