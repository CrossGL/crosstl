"""The WGSL shader stages that run in workgroups: compute, and the mesh and task stages of ``wgpu_mesh_shader``."""

from __future__ import annotations

from ..semantics.wgsl_mesh_stages import MESH_OUTPUT, TASK_PAYLOAD

__all__ = [
    "WORKGROUP_INPUT_BUILTINS",
    "WORKGROUP_STAGES",
    "workgroup_stage_attributes",
]

WORKGROUP_STAGES = frozenset({"compute", "mesh", "task"})
WORKGROUP_INPUT_BUILTINS = frozenset(
    {
        "global_invocation_id",
        "local_invocation_id",
        "local_invocation_index",
        "num_subgroups",
        "num_workgroups",
        "subgroup_id",
        "subgroup_invocation_id",
        "subgroup_size",
        "workgroup_id",
    }
)


def workgroup_stage_attributes(codegen, stage_node, stage_name):
    """The attributes of the entry point of ``stage_node`` that name its stage, output variable and payload."""
    annotations = getattr(stage_node, "annotations", None) or {}

    def name(key):
        return codegen.module_identifier_name(annotations[key])

    attributes = [
        f"@mesh({name(MESH_OUTPUT)})" if stage_name == "mesh" else f"@{stage_name}"
    ]
    if TASK_PAYLOAD in annotations:
        attributes.append(f"@payload({name(TASK_PAYLOAD)})")
    return attributes
