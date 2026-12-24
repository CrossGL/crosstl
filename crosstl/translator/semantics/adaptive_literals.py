"""Large integer literals that take the type of the other operand.

An integer literal without a suffix has no type of its own in HLSL and Mojo: beside a ``uint``, ``2654435761`` is a
``uint``, and ``n * 2654435761`` wraps at 32 bits (DXC multiplies ``uint`` values; Mojo converts an ``IntLiteral`` to
the ``UInt32`` of the other operand). In CrossGL the same literal does not fit an ``int`` and is an ``int64_t``, so the
operation was done with 64 bits and kept the upper half. The other importers write the suffix themselves.
"""

from __future__ import annotations

from .. import ast as A
from .scoped_walk import ScopedWalker

__all__ = ["type_adaptive_literals"]

_SOURCES = frozenset({"directx", "hlsl", "mojo"})
_SHIFTS = frozenset({"<<", ">>"})


class _AdaptiveLiterals(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.changed = 0

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode) and node.var_type is None:
            inferred = self.scope.infer(node.initial_value)
            if inferred is not None and inferred.lanes == 1 and inferred.bits == 32:
                name = {"u": "uint", "i": "int", "f": "float"}.get(inferred.kind)
                self.scope.declare(node.name, name and A.PrimitiveType(name))

    def visit(self, node):
        if not isinstance(node, A.BinaryOpNode) or node.operator in _SHIFTS:
            return
        for literal, other in ((node.left, node.right), (node.right, node.left)):
            if (
                not isinstance(literal, A.LiteralNode)
                or not isinstance(literal.value, int)
                or not 2**31 <= literal.value < 2**32
                or getattr(literal.literal_type, "name", None) != "int64_t"
            ):
                continue
            kind = self.scope.infer(other)
            if kind is not None and kind.kind == "u" and kind.bits == 32:
                literal.literal_type = A.PrimitiveType("uint")
                self.changed += 1


def type_adaptive_literals(program, source) -> int:
    """Make the large literals of ``program`` beside a ``uint`` operand ``uint``; returns how many."""
    if str(source or "").lower() not in _SOURCES:
        return 0
    walker = _AdaptiveLiterals(program)
    walker.run_program()
    return walker.changed
