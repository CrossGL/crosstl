"""Constants of a function that a case label or an array length reads.

C++ and Slang take ``const int n = 4;`` and ``static const int n = 4;`` of a function as constant expressions, and their
readers write both as plain variables, which no target accepts in ``case n:`` or ``float v[n];``.
:func:`keep_local_constants` makes such a variable a constant again, and those its value reads.
"""

from __future__ import annotations

from functools import cached_property

from .. import ast as A
from .enum_values import enum_values, integer_value
from .hub_types import iter_functions
from .rewrite import child_values

__all__ = ["keep_local_constants"]

_CONSTANT = frozenset({"const", "constant", "constexpr"})
_SCOPES = (A.BlockNode, A.ForNode, A.SwitchNode)
_OUTER = ()


def keep_local_constants(program) -> None:
    """Declare every local variable that a case label or an array length reads as a constant."""
    walk = _Walk(program)
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if isinstance(body, A.ASTNode):
            walk.visit(body, {p.name: None for p in function.parameters or []})


class _Walk:
    """Visits a function with its variables, ``name -> (declaration, what its value reads)``."""

    def __init__(self, program):
        self.program = program

    @cached_property
    def enumerators(self):
        return enum_values(self.program)

    def visit(self, node, known) -> None:
        if isinstance(node, _SCOPES):
            known = dict(known)
        if isinstance(node, A.CaseNode):
            self.constant_expression(node, "value", known)
        elif isinstance(node, A.VariableNode):
            declared = node.var_type
            while isinstance(declared, A.ArrayType):
                self.constant_expression(declared, "size", known)
                declared = declared.element_type
        for child in child_values(node):
            if isinstance(child, A.ASTNode) and not isinstance(child, A.TypeNode):
                self.visit(child, known)
        if isinstance(node, A.VariableNode):
            known[node.name] = node, _read(node.initial_value, known)

    def constant_expression(self, node, field, known) -> None:
        """Make the variables that the constant expression in ``field`` of ``node`` reads constants."""
        read = _read(getattr(node, field), known)
        if any(read.values()):
            self.settle(node, field, read, A.PrimitiveType("int"))

    def settle(self, node, field, read, kind) -> None:
        """Declare the variables in ``read`` as constants.

        SPIR-V, WGSL and Slang output evaluate a constant without the program's enumerators, so an expression that
        reads one becomes its number, of type ``kind``.
        """
        for variable, inner in filter(None, read.values()):
            qualifiers = list(variable.qualifiers or [])
            if variable.initial_value is None or "mut" in map(str, qualifiers):
                continue
            if _CONSTANT.isdisjoint(map(str, qualifiers)):
                variable.qualifiers = [*qualifiers, "const"]
                variable.is_mutable = False
            self.settle(variable, "initial_value", inner, variable.var_type)
        self.write_number(node, field, read, kind)

    def write_number(self, node, field, read, kind) -> None:
        if not any(
            entry is _OUTER and name in self.enumerators for name, entry in read.items()
        ):
            return
        value = self.value(getattr(node, field), read)
        if value is not None:
            literal = A.LiteralNode(abs(value), kind)
            setattr(node, field, literal if value >= 0 else A.UnaryOpNode("-", literal))

    def value(self, expression, read):
        known = {}
        for name, entry in read.items():
            if entry is _OUTER:
                known[name] = self.enumerators.get(name)
            elif entry:
                known[name] = self.value(entry[0].initial_value, entry[1])
        return integer_value(expression, known)


def _read(expression, known) -> dict:
    """What each name that ``expression`` reads stands for: a variable, ``None`` or something outside the function."""
    if not isinstance(expression, A.ASTNode) or isinstance(expression, A.LiteralNode):
        return {}
    names = [node.name for node in expression.walk() if type(node) is A.IdentifierNode]
    return {name: known.get(name, _OUTER) for name in names}
