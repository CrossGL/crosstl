"""Core-module functions that only tell the compiler more about a value: its alignment, or that it is uniform.

``loadAligned<16>(p)`` reads ``*p`` and ``storeAligned<16>(p, v)`` writes it, with a promise about the address, and
``asDynamicUniform(x)`` is ``x`` (``core.meta.slang``, Slang v2026.20). ``usesNativeSpirvDescriptorHandle<T>()`` is
``false`` there without SPIR-V's descriptor heap extension, which CrossTL does not write.
"""

from __future__ import annotations

from .slang_object_nodes import nodes_below
from .slang_type_names import split_generic
from .SlangAst import AssignmentNode, ASTNode, FunctionCallNode, UnaryOpNode

__all__ = ["lower_marked_access"]

_NAMES = frozenset(
    {
        "asDynamicUniform",
        "loadAligned",
        "storeAligned",
        "usesNativeSpirvDescriptorHandle",
    }
)


def _plain(node):
    """What the call says without the promise; ``node`` itself when it is another call."""
    if not isinstance(node, FunctionCallNode):
        return node
    name = split_generic(node.name)[0]
    if name == "asDynamicUniform" and len(node.args) == 1:
        return node.args[0]
    if name == "loadAligned" and len(node.args) == 1:
        return UnaryOpNode("*", node.args[0])
    if name == "storeAligned" and len(node.args) == 2:
        return AssignmentNode(UnaryOpNode("*", node.args[0]), node.args[1], "=")
    if name == "usesNativeSpirvDescriptorHandle":
        return "false"
    return node


def lower_marked_access(ast):
    roots = [value for value in vars(ast).values() if isinstance(value, list)]
    if {function.name for function in ast.functions} & _NAMES:
        return
    # A node is replaced before the walk goes below it, so a call inside a call is seen too.
    for node in nodes_below(roots):
        for field, value in list(vars(node).items()):
            if isinstance(value, list):
                value[:] = [_unwrapped(item) for item in value]
            elif isinstance(value, ASTNode):
                setattr(node, field, _unwrapped(value))


def _unwrapped(node):
    made = _plain(node)
    while made is not node:
        node, made = made, _plain(made)
    return node
