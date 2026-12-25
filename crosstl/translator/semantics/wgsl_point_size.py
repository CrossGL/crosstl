"""A point size of one in WGSL output, which WebGPU's points have anyway.

Vulkan and OpenGL ES want ``gl_PointSize = 1.0;`` from a vertex stage that draws points. WebGPU has no point size: a
point covers one pixel (WebGPU, ``GPUPrimitiveTopology``). :func:`drop_unit_point_size` removes such writes and the
structure member they fill. Another size stays, and WGSL output refuses it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_structs
from .stage_varyings import builtin, slots

__all__ = ["drop_unit_point_size"]

_BUILTIN = "gl_PointSize"


def _is_one(node):
    return isinstance(node, A.LiteralNode) and str(node.value).rstrip("fFuU") in (
        "1",
        "1.0",
        "1.",
    )


def drop_unit_point_size(program, target) -> None:
    if target not in ("wgsl", "webgpu") or not isinstance(program, A.ShaderNode):
        return
    places = {
        struct.name: (struct, index)
        for struct in iter_structs(program)
        for index, member in enumerate(getattr(struct, "members", None) or [])
        if builtin(member) == _BUILTIN
    }
    if not places:
        return
    members = {struct.members[index].name for struct, index in places.values()}
    writes, calls, uses = [], [], 0
    for parent, _field, _key, node in slots(program):
        if isinstance(node, A.MemberAccessNode) and node.member in members:
            uses += 1
        value = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if (
            isinstance(value, A.AssignmentNode)
            and value.operator == "="
            and isinstance(value.target, A.MemberAccessNode)
            and value.target.member in members
            and _is_one(value.value)
            and isinstance(parent, A.BlockNode)
        ):
            writes.append((parent, node))
        name = call_name(node) if isinstance(node, A.FunctionCallNode) else None
        if name in places and node.arguments:
            struct, index = places[name]
            if len(node.arguments) != len(struct.members) or not _is_one(
                node.arguments[index]
            ):
                return
            calls.append((node, index))
        if isinstance(node, A.ArrayLiteralNode):
            return
    if uses != len(writes) or not (writes or calls):
        return
    for block, statement in writes:
        block.statements[:] = [s for s in block.statements if s is not statement]
    for node, index in calls:
        del node.arguments[index]
    for struct, index in places.values():
        del struct.members[index]
