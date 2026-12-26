"""The WGSL shader stages beside vertex and fragment: compute, and the mesh, task and ray stages of wgpu's extensions."""

from __future__ import annotations

from ..semantics.wgsl_mesh_stages import MESH_OUTPUT, TASK_PAYLOAD
from ..semantics.wgsl_ray_stages import RAY_PAYLOAD
from .wgsl_ray_stages import RAY_STAGE_BUILTINS

__all__ = [
    "EXPLICIT_LEVEL_STAGES",
    "RAY_STAGES",
    "WORKGROUP_INPUT_BUILTINS",
    "WORKGROUP_STAGES",
    "stage_attributes",
]

WORKGROUP_STAGES = frozenset({"compute", "mesh", "task"})
RAY_STAGES = frozenset(RAY_STAGE_BUILTINS)
# The stages without derivatives in which a texture read without a level reads level 0.
EXPLICIT_LEVEL_STAGES = WORKGROUP_STAGES | RAY_STAGES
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


def stage_attributes(codegen, stage_node, stage_name):
    """The attributes of the entry point of ``stage_node`` that name its stage, output variable and payload."""
    annotations = getattr(stage_node, "annotations", None) or {}

    def name(key):
        return codegen.module_identifier_name(annotations[key])

    if stage_name == "mesh":
        attributes = [f"@mesh({name(MESH_OUTPUT)})"]
    elif stage_name in ("ray_miss", "ray_closest_hit", "ray_any_hit"):
        attributes = [f"@{stage_name[len('ray_'):]}"]
    else:
        attributes = [f"@{stage_name}"]
    if RAY_PAYLOAD in annotations:
        attributes.append(f"@incoming_payload({name(RAY_PAYLOAD)})")
    if TASK_PAYLOAD in annotations:
        attributes.append(f"@payload({name(TASK_PAYLOAD)})")
    return attributes
