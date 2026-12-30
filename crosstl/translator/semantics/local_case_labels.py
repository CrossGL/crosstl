"""Constants of a function as labels of a ``switch`` in Slang and SPIR-V output.

HLSL, GLSL and MSL take ``const uint quarter = 8;`` of a function as a constant expression. slangc evaluates only
``static const`` there and refuses ``case quarter:`` (E39999), so :func:`write_local_case_labels` writes the value.
``case quarter + 1:`` gets its value too. SPIR-V's ``OpSwitch`` takes nothing but numbers.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.array_utils import (
    collect_literal_int_constants,
    evaluate_literal_int_expression,
)
from .hub_types import iter_functions
from .rewrite import child_values, replace_identifier

__all__ = ["write_local_case_labels"]

_CONSTANT = frozenset({"const", "constant", "constexpr"})
_SCOPES = (A.BlockNode, A.ForNode, A.SwitchNode)


def write_local_case_labels(program, target) -> None:
    """Replace each case label that reads an integer constant of its function by its value."""
    if target not in {"slang", "vulkan"}:
        return
    labels = None
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if not isinstance(body, A.ASTNode) or not any(
            isinstance(node, A.CaseNode)
            and not isinstance(node.value, (A.LiteralNode, type(None)))
            for node in body.walk()
        ):
            continue
        labels = labels or _Labels(program)
        labels.visit(body, {p.name: None for p in function.parameters or []})


def _is_constant(variable):
    return variable.initial_value is not None and not _CONSTANT.isdisjoint(
        map(str, variable.qualifiers or [])
    )


class _Labels:
    """Walks a function with the names that its statements declare, ``name -> constant`` or ``None``."""

    def __init__(self, program):
        self.constants = [
            *(program.constants or []),
            *(
                _constant(variable)
                for variable in program.global_variables or []
                if isinstance(variable, A.VariableNode) and _is_constant(variable)
            ),
        ]

    def value(self, expression, known):
        """The integer that ``expression`` computes from constants, or ``None``."""
        outer = [constant for constant in self.constants if constant.name not in known]
        inner = [constant for constant in known.values() if constant is not None]
        found = collect_literal_int_constants([*outer, *inner])
        return evaluate_literal_int_expression(expression, found)

    def visit(self, node, known):
        if isinstance(node, _SCOPES):
            known = dict(known)
        if isinstance(node, A.CaseNode) and isinstance(node.value, A.ASTNode):
            self.write(node, known)
        for child in child_values(node):
            if isinstance(child, A.ASTNode):
                self.visit(child, known)
        if isinstance(node, A.VariableNode):
            known[node.name] = None
            if _is_constant(node):
                value = self.value(node.initial_value, known)
                if value is not None:
                    known[node.name] = _constant(node, _literal(value, node.var_type))

    def write(self, case, known):
        """Write the value of a label that names one of the constants in ``known``."""
        read = [
            known[node.name]
            for node in case.value.walk()
            if isinstance(node, A.IdentifierNode) and known.get(node.name)
        ]
        if not read:
            return
        value = self.value(case.value, known)
        if value is not None:
            case.value = _literal(value, read[0].const_type)
        else:
            # ``case int(NEXT):`` with an unsigned constant becomes ``case int(7u):``.
            for constant in read:
                replace_identifier(case.value, constant.name, constant.value)


def _constant(variable, value=None):
    value = variable.initial_value if value is None else value
    return A.ConstantNode(variable.name, variable.var_type, value)


def _literal(value, declared):
    literal = A.LiteralNode(abs(int(value)), declared)
    return A.UnaryOpNode("-", literal) if value < 0 else literal
