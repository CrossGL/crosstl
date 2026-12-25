"""Domain shaders that read no control point of their patch, for HLSL and Slang.

A Metal post-tessellation function states how many control points its patch has, and need not read them::

    [[patch(quad, 4)]] vertex Out terrain(float2 uv [[position_in_patch]], uint patch [[patch_id]], ...)

The Metal import writes that count as ``@patch_size(4)`` on the evaluation stage's entry. Direct3D compares the
control points of the domain shader with those that the hull shader outputs when the pipeline is created
(``D3D12_MESSAGE_ID_CREATEGRAPHICSPIPELINESTATE_HS_DS_CONTROL_POINT_COUNT_MISMATCH``), and HLSL takes the domain
shader's count from its ``OutputPatch<T, N>`` parameter alone. :func:`declare_unread_control_points` declares that
parameter with a structure without members, which any hull shader of ``N`` control points matches.
"""

from __future__ import annotations

from .. import ast as A
from .hlsl_geometry_streams import EMPTY_STREAM_VERTEX_ATTRIBUTE
from .hlsl_unsigned_system_values import TARGETS, declared_names
from .stage_varyings import literal_int, stage_name, stages

__all__ = ["declare_unread_control_points"]


def _fresh(base, taken):
    name, index = base, 1
    while name in taken:
        index += 1
        name = f"{base}{index}"
    return name


def declare_unread_control_points(program, target) -> int:
    """Give each domain shader that only states its number of control points an ``OutputPatch`` of them, in place."""
    if str(target or "").lower() not in {*TARGETS, "slang"} or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    changed = 0
    for stage in stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is None or stage_name(stage) != "tessellation_evaluation":
            continue
        count = None
        for attribute in entry.attributes or []:
            if str(attribute.name).lower() == "patch_size":
                count = literal_int((attribute.arguments or [None])[0])
        types = {getattr(p.param_type, "name", None) for p in entry.parameters or []}
        if count is None or "OutputPatch" in types:
            continue
        entry.attributes = [
            attribute
            for attribute in entry.attributes
            if str(attribute.name).lower() != "patch_size"
        ]
        structure = _fresh(
            "UnreadControlPoint", {s.name for s in program.structs or []}
        )
        empty = A.AttributeNode(EMPTY_STREAM_VERTEX_ATTRIBUTE, [])
        program.structs = [
            *(program.structs or []),
            A.StructNode(structure, [], attributes=[empty]),
        ]
        patch = A.NamedType(
            "OutputPatch",
            [A.NamedType(structure), A.LiteralNode(count, A.PrimitiveType("int"))],
        )
        name = _fresh("unread_patch", declared_names(entry))
        entry.parameters = [
            *(entry.parameters or []),
            A.ParameterNode(name=name, param_type=patch, qualifiers=["const"]),
        ]
        changed += 1
    return changed
