"""Structures without members in the interface of an entry point.

Skia's Metal shaders declare ``struct Inputs {};`` and take ``Inputs _in [[stage_in]]`` when a fragment has no inputs,
and HLSL accepts the same. A structure of HLSL, WGSL and GLSL output that has no members gets one, which has no
semantic, location or built-in value. :func:`drop_empty_stage_structures` removes such a parameter, and declares a
local in its place if the body names it, and lets an entry point that returns such a structure return nothing.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slot_list, get_child, is_pure, iter_subtree_nodes
from .stage_varyings import GLSL_TARGETS, stages, type_name

__all__ = ["drop_empty_stage_structures"]

_TARGETS = GLSL_TARGETS | {"directx", "hlsl", "webgl", "webgpu", "wgsl"}


def _empty_structures(program):
    names = {}
    for struct in [
        *(program.structs or []),
        *(
            struct
            for stage in stages(program)
            for struct in getattr(stage, "local_structs", None) or []
        ),
    ]:
        if type(struct) is A.StructNode:
            names[struct.name] = not (struct.members or struct.generic_params)
    return {name for name, empty in names.items() if empty}


def _return_nothing(node):
    """Takes the value from each ``return`` below ``node``, and keeps its effects as a statement."""
    if isinstance(node, (A.LambdaNode, A.FunctionNode)):
        return
    if isinstance(node, A.BlockNode):
        statements = []
        for statement in node.statements:
            if isinstance(statement, A.ReturnNode) and statement.value is not None:
                if not is_pure(statement.value):
                    statements.append(A.ExpressionStatementNode(statement.value))
                statement = A.ReturnNode(None)
            statements.append(statement)
        node.statements[:] = statements
    elif isinstance(node, A.ReturnNode):
        node.value = None
        return
    for field, key in child_slot_list(node):
        _return_nothing(get_child(node, field, key))


def drop_empty_stage_structures(program, target) -> None:
    """Take structures without members out of the interfaces of ``program``'s entry points."""
    if str(target or "").lower() not in _TARGETS:
        return
    empty = _empty_structures(program)
    if not empty:
        return
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        body = getattr(entry, "body", None)
        if not isinstance(body, A.BlockNode):
            continue
        used = {
            node.name
            for node in iter_subtree_nodes(body)
            if isinstance(node, A.IdentifierNode)
        }
        kept, locals_ = [], []
        for parameter in entry.parameters or []:
            if type_name(parameter.param_type) not in empty:
                kept.append(parameter)
            elif parameter.name in used:
                locals_.append(A.VariableNode(parameter.name, parameter.param_type))
        if len(kept) != len(entry.parameters or []):
            entry.parameters[:] = kept
            body.statements[:0] = locals_
        if type_name(entry.return_type) in empty:
            entry.return_type = A.PrimitiveType("void")
            _return_nothing(body)
