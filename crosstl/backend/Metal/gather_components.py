"""The component that a texture's ``gather`` reads: ``component::y``, or ``component(1)`` as slangc writes it."""

from __future__ import annotations

from .MetalAst import FunctionCallNode, VariableNode, VectorConstructorNode

__all__ = ["gather_component"]


def _constant(node):
    while isinstance(node, VectorConstructorNode) and len(node.args) == 1:
        node = node.args[0]
    text = str(node).rstrip("uU") if isinstance(node, (str, int)) else ""
    return int(text) if text.isdigit() else None


def gather_component(argument):
    """The letter of the component that ``argument`` of a ``gather`` call selects, or None for an offset."""
    if isinstance(argument, VariableNode):
        scope, _, name = str(argument.name).rpartition("::")
        if scope.rpartition("::")[2] == "component" and name in {"x", "y", "z", "w"}:
            return name
    if (
        isinstance(argument, FunctionCallNode)
        and str(argument.name).rpartition("::")[2] == "component"
        and len(argument.args) == 1
    ):
        index = _constant(argument.args[0])
        return "xyzw"[index] if index is not None and index < 4 else None
    return None
