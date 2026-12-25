"""The mesh output counts that only the first invocation sets, set by all of them.

``if (gl_LocalInvocationIndex == 0) { SetMeshOutputsEXT(4, 2); }`` is valid GLSL and SPIR-V: the counts of the first
invocation are the ones that count (GL_EXT_mesh_shader). HLSL, Slang and Metal output need the call on every path to
a write of the outputs. :func:`set_counts_in_every_invocation` takes the call out of the condition when its arguments
have one value for the whole workgroup.
"""

from __future__ import annotations

from .. import ast as A
from .stage_varyings import builtin, replace_statement, slots, stage_name, stages

__all__ = ["set_counts_in_every_invocation"]

_TARGETS = frozenset({"directx", "slang", "metal"})
_INDEX = "gl_LocalInvocationIndex"
# Built-ins with one value for all invocations of a workgroup.
_SHARED = frozenset({"gl_WorkGroupID", "gl_NumWorkGroups", "gl_WorkGroupSize"})


def _is_zero(node):
    return isinstance(node, A.LiteralNode) and str(node.value).rstrip("uU") == "0"


def _names_first(condition, indices):
    """Whether ``condition`` holds in the first invocation alone."""
    if not isinstance(condition, A.BinaryOpNode) or condition.operator != "==":
        return False
    sides = condition.left, condition.right
    return any(
        isinstance(side, A.IdentifierNode) and side.name in indices and _is_zero(other)
        for side, other in (sides, sides[::-1])
    )


def _is_shared(node, shared):
    """Whether the count ``node`` has one value for the whole workgroup."""
    if isinstance(node, A.LiteralNode):
        return True
    if isinstance(node, A.IdentifierNode):
        return node.name in shared
    if isinstance(node, A.MemberAccessNode):
        return _is_shared(node.object_expr, shared)
    if isinstance(node, A.BinaryOpNode):
        return _is_shared(node.left, shared) and _is_shared(node.right, shared)
    return False


def _lone_call(branch):
    statements = branch.statements if isinstance(branch, A.BlockNode) else [branch]
    if len(statements) != 1:
        return None
    call = statements[0]
    if isinstance(call, A.ExpressionStatementNode):
        call = call.expression
    if isinstance(call, A.MeshOpNode) and call.operation == "SetMeshOutputCounts":
        return call
    return None


def set_counts_in_every_invocation(program, target) -> None:
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    for stage in stages(program):
        if stage_name(stage) != "mesh" or getattr(stage, "entry_point", None) is None:
            continue
        entry = stage.entry_point
        indices, shared = {_INDEX}, set(_SHARED)
        for parameter in entry.parameters or []:
            name = builtin(parameter)
            if name == _INDEX:
                indices.add(parameter.name)
            elif name in _SHARED:
                shared.add(parameter.name)
        shared.update(constant.name for constant in program.constants or [])
        shared.update(
            variable.name
            for variable in program.global_variables or []
            if "const" in {str(item) for item in variable.qualifiers or []}
        )
        assigned = {
            node.name
            for _parent, _field, _key, node in slots(entry.body)
            if isinstance(node, A.VariableNode)
        }
        for _parent, _field, _key, node in list(slots(entry.body)):
            if (
                isinstance(node, A.IfNode)
                and node.else_branch is None
                and _names_first(node.condition, indices - assigned)
            ):
                call = _lone_call(node.then_branch)
                if call is not None and all(
                    _is_shared(argument, shared - assigned)
                    for argument in call.arguments
                ):
                    replace_statement(
                        entry.body, node, [A.ExpressionStatementNode(call)]
                    )
