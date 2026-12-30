"""The buffers that a kernel only reads, where a buffer is an array parameter of the entry point.

HLSL, SPIR-V, WGSL, Slang and Metal output knows a read-only buffer by its type, ``StructuredBuffer<int>``. For GLSL,
OpenCL, Rust and Mojo a buffer is a parameter such as ``int kind[]``, whatever the source says about it. Every invocation
of a workgroup reads the same value from an element that nobody writes, so ``switch (kind[0])`` takes one way for all.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, is_pure_callee
from .rewrite import child_values

__all__ = ["unwritten_buffers"]


def unwritten_buffers(entry):
    """The names of the array parameters of the kernel ``entry`` of which it does nothing but read elements."""
    names = {
        parameter.name
        for parameter in entry.parameters or []
        if isinstance(parameter.param_type, A.ArrayType)
        and not {"out", "inout"} & {str(q) for q in parameter.qualifiers or []}
        and any(a.name == "binding" for a in parameter.attributes or [])
    }
    pending = [entry.body] if names else []
    while pending and names:
        node = pending.pop()
        if isinstance(node, list):
            pending += node
            continue
        if isinstance(node, A.IdentifierNode):
            # Only the elements below are read; anything else may keep the buffer's address.
            names.discard(node.name)
            continue
        if isinstance(node, A.AssignmentNode):
            names.discard(_buffer(node.target))
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            names.discard(_buffer(node.operand))
        elif isinstance(node, A.VariableNode):
            names.discard(node.name)
        elif isinstance(node, A.FunctionCallNode) and not is_pure_callee(
            call_name(node)
        ):
            names.difference_update(map(_buffer, node.arguments))
        children = child_values(node)
        if isinstance(node, A.ArrayAccessNode) and isinstance(
            children[0], A.IdentifierNode
        ):
            children = children[1:]
        pending += children
    return names


def _buffer(place):
    """The name of the variable that ``place`` is a part of, or ``None``."""
    while isinstance(place, (A.ArrayAccessNode, A.MemberAccessNode, A.SwizzleNode)):
        place = child_values(place)[0]
    return place.name if isinstance(place, A.IdentifierNode) else None
