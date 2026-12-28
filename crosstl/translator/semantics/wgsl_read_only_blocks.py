"""Storage blocks that no stage writes, declared read-only for WGSL's vertex stages.

GLSL's ``buffer Transforms { mat4 m[]; };`` and Metal's ``device float4*`` may be written, whether the program does so
or not. WebGPU gives a vertex stage read-only storage alone, and Tint refuses ``var<storage, read_write>`` there.
:func:`mark_unwritten_blocks` adds ``readonly`` to each storage block of a program with a vertex stage whose every use
is a plain read.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, is_pure_callee
from .stage_varyings import slots, stage_name, stages

__all__ = ["mark_unwritten_blocks"]

_WRITABLE_BUFFER = "RWStructuredBuffer"
_ACCESS = frozenset({"readonly", "writeonly"})
_STORAGE = frozenset({"buffer", "device", "glsl_buffer_block"})
_PLACES = (A.MemberAccessNode, A.ArrayAccessNode, A.PointerAccessNode)
# Where the value of a place is read and nothing keeps a reference to it.
_READERS = (
    A.BinaryOpNode,
    A.TernaryOpNode,
    A.ReturnNode,
    A.SwizzleNode,
    A.IfNode,
    A.CastNode,
    A.ConstructorNode,
)


def _names(node):
    names = [str(item) for item in getattr(node, "qualifiers", None) or []]
    names += [str(item.name) for item in getattr(node, "attributes", None) or []]
    return {name.lower() for name in names}


def _declared_type(node):
    return getattr(node, "param_type", None) or getattr(node, "var_type", None)


def _is_structured_buffer(node):
    declared = _declared_type(node)
    return isinstance(declared, A.NamedType) and declared.name == _WRITABLE_BUFFER


def _is_writable(node):
    names = _names(node)
    return not names & _ACCESS and (
        _is_structured_buffer(node) or bool(names & _STORAGE)
    )


def _object_field(parent, field):
    return field in ("object_expr", "array_expr", "pointer_expr")


def _is_read(parents, node):
    """Whether the use of the block at ``node`` reads a value and cannot write one."""
    parent, field = parents[id(node)]
    whole = True
    while isinstance(parent, _PLACES) and _object_field(parent, field):
        node, whole = parent, False
        parent, field = parents[id(node)]
    if whole:
        return isinstance(parent, A.FunctionCallNode) and call_name(parent) in (
            "buffer_load",
            "buffer_dimensions",
        )
    if isinstance(parent, _PLACES):
        return True  # An index.
    if isinstance(parent, A.AssignmentNode):
        return field == "value"
    if isinstance(parent, A.UnaryOpNode):
        return parent.operator in ("-", "+", "!", "~")
    if isinstance(parent, A.VariableNode):
        declared = parent.var_type
        return not isinstance(declared, (A.PointerType, A.ReferenceType))
    if isinstance(parent, A.FunctionCallNode):
        return is_pure_callee(str(call_name(parent) or ""))
    return isinstance(parent, _READERS)


def mark_unwritten_blocks(program, target) -> None:
    if target not in ("wgsl", "webgpu") or not isinstance(program, A.ShaderNode):
        return
    if not any(stage_name(stage) == "vertex" for stage in stages(program)):
        return
    owners = [program, *stages(program)]
    declarations = [
        declaration
        for owner in owners
        for declaration in (
            getattr(
                owner,
                "global_variables" if owner is program else "local_variables",
                None,
            )
            or []
        )
    ]
    for stage in stages(program):
        declarations += getattr(stage.entry_point, "parameters", None) or []
    blocks = {}
    for node in declarations:
        if _is_writable(node):
            blocks.setdefault(node.name, []).append(node)
    if not blocks:
        return
    parents, uses = {}, []
    for parent, field, _key, node in slots(program):
        if not isinstance(node, A.ASTNode):
            continue
        if isinstance(node, A.IdentifierNode) and node.name in blocks:
            if id(node) in parents:
                return  # A node with two parents.
            uses.append(node)
        parents[id(node)] = parent, field
    written = {node.name for node in uses if not _is_read(parents, node)}
    for name, declared in blocks.items():
        if name in written:
            continue
        for node in declared:
            if _is_structured_buffer(node):
                _declared_type(node).name = "StructuredBuffer"
            else:
                node.qualifiers = [*(node.qualifiers or []), "readonly"]
