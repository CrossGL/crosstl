"""Entry-input members naming a built-in the stage does not have.

An HLSL struct shared by two stages carries the semantics of both: a vertex output struct read as the pixel input
keeps ``[[vk::builtin("PointSize")]] float size : PSIZE``. SPIR-V has no ``PointSize`` input in a fragment shader
(Vulkan's ``VUID-PointSize-PointSize-04314``), so the member cannot become an interface variable there. When no
function of the program reads a member of that name (``out.size = 4.0`` in the vertex stage only writes one), the
member's value cannot be observed and the entry's copy
of the struct takes an undefined value for it; a member that is read is still refused by the emitter. The member of
that name of another structure (``uniforms.size``) is another member.
"""

from __future__ import annotations

from ..semantics.member_reads import reads_member

__all__ = ["unread_unavailable_builtin_input"]


def unread_unavailable_builtin_input(
    emitter, program, execution_model, node, type_id, member_name, struct
):
    """Whether member ``member_name`` of entry input ``struct`` names a built-in ``execution_model`` lacks and nothing reads it."""
    if program is None or execution_model is None or node is None:
        return False
    semantic = emitter.entry_point_interface_semantic(
        execution_model, "Input", node, type_id, member_name
    )
    info = emitter.stage_builtin_info(str(semantic)) if semantic is not None else None
    if info is None or execution_model in info[3]:
        return False
    return not reads_member(program, member_name, struct)
