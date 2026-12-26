"""Functions whose integer arithmetic on known values may wrap, as a hash's does: ``h = 2166136261u; h *= 31u;``.

rustc follows a local's known value through the function and denies an operation it sees leave its type
(``arithmetic_overflow``). rust-gpu's arithmetic wraps, as the source's does, so the function allows it.
"""

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    IdentifierNode,
    LiteralNode,
    UnaryOpNode,
    VariableNode,
)
from ..semantics.rewrite import iter_subtree_nodes

__all__ = ["rust_constant_overflow_attribute"]

_LARGE = 1 << 15
_ARITHMETIC = frozenset({"+", "-", "*", "<<"})


def _integer(node):
    while isinstance(node, UnaryOpNode) and node.operator == "-":
        node = node.operand
    if not isinstance(node, LiteralNode) or isinstance(node.value, bool):
        return None
    try:
        return int(str(node.value).rstrip("uUlL"), 0)
    except ValueError:
        return None


def _reads(node, names):
    return isinstance(node, IdentifierNode) and node.name in names


def rust_constant_overflow_attribute(func) -> str:
    """The attribute line for ``func``, empty where no local that starts as a large constant is computed with."""
    body = getattr(func, "body", None)
    if body is None:
        return ""
    nodes = list(iter_subtree_nodes(body))
    names = {
        node.name
        for node in nodes
        if isinstance(node, VariableNode)
        and (_integer(node.initial_value) or 0) >= _LARGE
    }
    if not names:
        return ""
    for node in nodes:
        if isinstance(node, BinaryOpNode) and node.operator in _ARITHMETIC:
            found = _reads(node.left, names) or _reads(node.right, names)
        elif isinstance(node, AssignmentNode):
            found = str(node.operator).rstrip("=") in _ARITHMETIC and _reads(
                node.target, names
            )
        else:
            continue
        if found:
            return "#[allow(arithmetic_overflow)]\n"
    return ""
