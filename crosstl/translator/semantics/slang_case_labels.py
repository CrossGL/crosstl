"""Constants of a function as labels of a ``switch`` in Slang output.

HLSL, GLSL and MSL take ``const uint quarter = 8;`` of a function as a constant expression. slangc evaluates only
``static const`` there and refuses ``case quarter:`` (E39999), so :func:`write_local_case_labels` writes the value.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from .hub_types import iter_functions
from .rewrite import clone

__all__ = ["write_local_case_labels"]


def _is_integer(node):
    if isinstance(node, A.UnaryOpNode) and node.operator in {"-", "+", "~"}:
        node = node.operand
    return isinstance(node, A.LiteralNode) and isinstance(node.value, int)


def write_local_case_labels(program, target) -> None:
    """Replace each case label that names an integer constant of its function by the constant's value."""
    if target != "slang":
        return
    for function in iter_functions(program):
        nodes = list(walk_ast_values(function.body))
        labels = [
            node
            for node in nodes
            if isinstance(node, A.CaseNode) and isinstance(node.value, A.IdentifierNode)
        ]
        if not labels:
            continue
        declared = {}
        for node in nodes:
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
        for label in labels:
            found = declared.get(label.value.name, ())
            if (
                len(found) == 1
                and "const" in (found[0].qualifiers or [])
                and _is_integer(found[0].initial_value)
            ):
                label.value = clone(found[0].initial_value)
