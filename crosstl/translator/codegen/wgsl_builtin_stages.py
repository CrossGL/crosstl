"""The shader stages in which WGSL has each built-in value.

WGSL has a built-in value only as an input or an output of some stages (WGSL section 13.3.1.1, "Built-in Inputs and
Outputs"). The other uses are refused by name here rather than handed to WGSL, which rejects them.
``primitive_index`` and ``clip_distances`` have modules of their own (:mod:`.wgsl_primitive_index`,
:mod:`.wgsl_clip_distances`).
"""

from __future__ import annotations

import re

from .wgsl_stage_io import WGSLStageIOUnsupportedError, refuse_unmapped_system_semantic
from .wgsl_workgroup_stages import WORKGROUP_STAGES

__all__ = ["refuse_misplaced_builtins"]

_WORKGROUP_INPUT = frozenset((stage, "input") for stage in WORKGROUP_STAGES)
_FRAGMENT_INPUT = frozenset({("fragment", "input")})
_VERTEX_INPUT = frozenset({("vertex", "input")})
_PLACES = {
    "barycentric": _FRAGMENT_INPUT,
    "barycentric_no_perspective": _FRAGMENT_INPUT,
    "draw_index": _VERTEX_INPUT | {("mesh", "input"), ("task", "input")},
    "frag_depth": frozenset({("fragment", "output")}),
    "front_facing": _FRAGMENT_INPUT,
    "global_invocation_id": _WORKGROUP_INPUT,
    "instance_index": _VERTEX_INPUT,
    "local_invocation_id": _WORKGROUP_INPUT,
    "local_invocation_index": _WORKGROUP_INPUT,
    "num_subgroups": _WORKGROUP_INPUT,
    "num_workgroups": _WORKGROUP_INPUT,
    "position": frozenset({("vertex", "output"), ("fragment", "input")}),
    "sample_index": _FRAGMENT_INPUT,
    "sample_mask": frozenset({("fragment", "input"), ("fragment", "output")}),
    "subgroup_id": _WORKGROUP_INPUT,
    "subgroup_invocation_id": _WORKGROUP_INPUT | _FRAGMENT_INPUT,
    "subgroup_size": _WORKGROUP_INPUT | _FRAGMENT_INPUT,
    "vertex_index": _VERTEX_INPUT,
    "workgroup_id": _WORKGROUP_INPUT,
}
_BUILTIN_RE = re.compile(r"@builtin\((\w+)\)")


def refuse_misplaced_builtins(codegen, entry_point, stage_name):
    """Refuse a built-in value that WGSL does not have at this place of ``entry_point``."""
    structs = codegen._stage_interface_structs_by_name
    for parameter in getattr(entry_point, "parameters", []) or []:
        struct = structs.get(
            codegen.struct_type_name(getattr(parameter, "param_type", None))
        )
        if struct is not None:
            _check_members(codegen, struct, stage_name, "input")
            continue
        context = f"{stage_name} entry-point parameter '{parameter.name}'"
        _check(codegen, parameter, stage_name, "input", context)
        if stage_name in WORKGROUP_STAGES and not codegen.is_stage_resource_parameter(
            parameter
        ):
            # Vertex and fragment parameters are checked where their locations are assigned.
            refuse_unmapped_system_semantic(codegen, parameter, context)
    struct = structs.get(
        codegen.struct_type_name(getattr(entry_point, "return_type", None))
    )
    if struct is not None:
        _check_members(codegen, struct, stage_name, "output")


def _check_members(codegen, struct, stage_name, direction):
    for member in getattr(struct, "members", []) or []:
        context = f"{stage_name} {direction} member {struct.name}.{member.name}"
        _check(codegen, member, stage_name, direction, context)


def _check(codegen, node, stage_name, direction, context):
    for name in _BUILTIN_RE.findall(codegen.wgsl_attributes(node.attributes)):
        places = _PLACES.get(name)
        if places is None or (stage_name, direction) in places:
            continue
        allowed = " or ".join(
            f"a {stage} shader {way}" for stage, way in sorted(places)
        )
        raise WGSLStageIOUnsupportedError(
            f"WGSL target cannot bind {context} to {name}; WGSL has it only as {allowed}"
        )
