"""One ``DispatchMesh`` call for the task shaders that launch mesh groups on several paths.

GLSL and SPIR-V let a task shader launch its mesh groups on any path, or on none, and often let only the first
invocation do it::

    if (total == 0) { return; }
    if (gl_LocalInvocationIndex == 0) { EmitMeshTasksEXT(total, 1, 1); }

DXC's validator asks for one ``DispatchMesh`` call that every invocation of the workgroup reaches, with the same group
counts in each of them. :func:`join_mesh_dispatches` keeps the counts in ``groupshared`` memory until the end::

    groupshared uint3 mesh_groups;

    if (index == 0) { mesh_groups = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (total != 0) {
        if (index == 0) { mesh_groups = uint3(total, 1, 1); }
    }
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(mesh_groups.x, mesh_groups.y, mesh_groups.z, payload);

Metal takes a grid size on any path, but its output waits for the whole threadgroup before it copies the payload, so
there a shader with a payload that launches nothing on some path gets the same form.

A workgroup of one invocation needs neither the barriers nor the shared memory. The call ends the
invocation in GLSL (GL_EXT_mesh_shader) as in HLSL. An entry point that returns from inside a loop keeps its form, and
the generator refuses it. Metal's grid size arrives in shared memory already (:mod:`....backend.Metal.mesh_import`).
"""

from __future__ import annotations

from .. import ast as A
from .glsl_mesh_stages import workgroup_sizes
from .rewrite import clone
from .single_exit import single_exit_body
from .stage_varyings import (
    FreshNames,
    builtin,
    literal_int,
    replace_statement,
    stage_name,
    stages,
)

__all__ = ["join_mesh_dispatches"]

_TARGETS = frozenset({"directx", "slang", "metal"})
_TASK_STAGES = frozenset({"task", "amplification", "object"})
_INDEX = "gl_LocalInvocationIndex"
_UINT = A.PrimitiveType("uint")
_UVEC3 = A.VectorType(_UINT, 3)


def join_mesh_dispatches(program, target) -> int:
    """Give each task entry of ``program`` one call that launches its mesh groups; returns how many changed."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    changed = 0
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if stage_name(stage) in _TASK_STAGES and isinstance(entry.body, A.BlockNode):
            changed += _join(program, stage, target)
    return changed


def _join(program, stage, target):
    entry = stage.entry_point
    statements = [clone(statement) for statement in entry.body.statements]
    body = A.BlockNode(statements)
    calls = [node for node in body.walk() if _is_call(node)]
    if not calls or _is_reached_by_all(statements):
        return False
    payloads = {_name(argument) for call in calls for argument in call.arguments[3:]}
    if len(payloads) > 1 or None in payloads:
        return False
    always_launches = _outcomes(statements) == {"launches"}
    if target == "metal" and (always_launches or not payloads):
        return False
    fresh = FreshNames(program)
    groups = fresh("mesh_groups")
    for statement in [node for node in body.walk() if _lone_call(node)]:
        counts = _lone_call(statement).arguments[:3]
        kept = _store(groups, A.FunctionCallNode(A.IdentifierNode("uvec3"), counts))
        replace_statement(body, statement, [kept, A.ReturnNode()])
    if any(_is_call(node) for node in body.walk()):
        return False
    joined = single_exit_body(entry, body.statements, fresh)
    if joined is None:
        return False
    is_alone = _invocations(stage, target) == 1
    zero = A.FunctionCallNode(
        A.IdentifierNode("uvec3"), [A.LiteralNode(0, _UINT) for _ in range(3)]
    )
    if is_alone:
        joined.insert(0, A.VariableNode(groups, _UVEC3, zero))
    else:
        shared = A.VariableNode(groups, _UVEC3, None, qualifiers=["groupshared"])
        program.global_variables = [*(program.global_variables or []), shared]
        if target != "metal":
            joined.append(_barrier())
        if not always_launches:
            first = A.BinaryOpNode(_index(entry, fresh), "==", A.LiteralNode(0, _UINT))
            clear = A.IfNode(first, A.BlockNode([_store(groups, zero)]))
            joined = [clear, _barrier(), *joined]
    counts = [A.MemberAccessNode(A.IdentifierNode(groups), axis) for axis in "xyz"]
    call = A.MeshOpNode("DispatchMesh", [*counts, *map(A.IdentifierNode, payloads)])
    entry.body.statements = [*joined, A.ExpressionStatementNode(call)]
    return True


def _is_call(node):
    return isinstance(node, A.MeshOpNode) and node.operation == "DispatchMesh"


def _lone_call(node):
    call = getattr(node, "expression", None)
    return (
        call if isinstance(node, A.ExpressionStatementNode) and _is_call(call) else None
    )


def _is_reached_by_all(statements):
    """Whether the first launch stands in the entry's own block and nothing returns before it."""
    for statement in statements:
        if _lone_call(statement):
            return True
        if any(
            isinstance(node, A.ReturnNode) or _is_call(node)
            for node in statement.walk()
        ):
            return False
    return False


def _outcomes(statements):
    """How control leaves ``statements``: it launches mesh groups, returns without that, or goes on."""
    found = set()
    for statement in statements:
        if _lone_call(statement):
            return found | {"launches"}
        if isinstance(statement, A.IfNode):
            branches = [statement.then_branch, statement.else_branch]
            branches += statement.else_if_bodies or []
            ends = set().union(*(_outcomes(_statements(branch)) for branch in branches))
            found |= ends - {"goes on"}
            if "goes on" not in ends:
                return found
        elif any(isinstance(n, A.ReturnNode) or _is_call(n) for n in statement.walk()):
            return found | {"returns"}
    return found | {"goes on"}


def _statements(branch):
    if branch is None:
        return []
    return branch.statements if isinstance(branch, A.BlockNode) else [branch]


def _name(node):
    return node.name if isinstance(node, A.IdentifierNode) else None


def _store(name, value):
    return A.ExpressionStatementNode(A.AssignmentNode(A.IdentifierNode(name), value))


def _barrier():
    call = A.FunctionCallNode(A.IdentifierNode("workgroupBarrier"), [])
    return A.ExpressionStatementNode(call)


def _invocations(stage, target):
    """The size of the workgroup, or ``None`` when it is not written as numbers."""
    size = 1
    for argument in workgroup_sizes(stage, target) or [None]:
        value = literal_int(argument)
        if value is None:
            return None
        size *= value
    return size


def _index(entry, fresh):
    """The invocation's index in its workgroup, which ``entry`` takes as a parameter."""
    for parameter in entry.parameters or []:
        if builtin(parameter) == _INDEX:
            return A.IdentifierNode(parameter.name)
    name = fresh("invocationIndex")
    attributes = [A.AttributeNode(_INDEX)]
    parameter = A.ParameterNode(name, clone(_UINT), attributes=attributes)
    entry.parameters = [*(entry.parameters or []), parameter]
    return A.IdentifierNode(name)
