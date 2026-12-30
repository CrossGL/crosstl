"""Parts that Metal's tessellation kernels share: the factor records and the compute stage around a kernel's body.

:mod:`.metal_tessellation_control` writes a hull shader in the HLSL form as such a kernel and
:mod:`.metal_glsl_tessellation_control` a tessellation control stage in the GLSL form.
"""

from __future__ import annotations

from ..ast import (
    ArrayType,
    AttributeNode,
    BlockNode,
    FunctionNode,
    LayoutQualifierNode,
    LiteralNode,
    PrimitiveType,
    ShaderStage,
    StageNode,
    StructMemberNode,
    StructNode,
)
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .metal_library_structs import METAL_LIBRARY_STRUCTS, is_metal_library_struct

__all__ = [
    "CONTROL_POINTS_ANNOTATION",
    "FACTOR_COUNTS",
    "FACTOR_STRUCTS",
    "MAX_PATCH_POINTS",
    "PATCH_TYPES",
    "MetalTessellationControlError",
    "compute_stage",
    "factor_structs",
]

PATCH_TYPES = {"tri": "triangle", "triangle": "triangle", "quad": "quad"}
FACTOR_STRUCTS = {
    "triangle": "MTLTriangleTessellationFactorsHalf",
    "quad": "MTLQuadTessellationFactorsHalf",
}
# The tessellation factors of each patch type: (edge count, inside count or None for a scalar).
FACTOR_COUNTS = {"triangle": (3, None), "quad": (4, 2)}
# gl_MaxPatchVertices and Direct3D's 32 control points; Metal's patches hold at most 32 too.
MAX_PATCH_POINTS = 32
# The number of output points of a GLSL-form control stage, on the kernel's stage and on its program.
CONTROL_POINTS_ANNOTATION = "metal_tessellation_control_points"


class MetalTessellationControlError(TranslationDiagnostic):
    """A tessellation control entry that has no Metal compute kernel."""

    code = CODE_PREFIX + "metal-tessellation-control-unsupported"

    def __init__(self, entry: str, reason: str):
        self.entry = entry
        super().__init__(
            f"tessellation control entry '{entry}': {reason} (Metal Shading Language Specification 2.18 and "
            "5.1.5)",
            target="metal",
        )


def _library_struct(name):
    members = []
    for element, member, length in METAL_LIBRARY_STRUCTS[name]:
        member_type = PrimitiveType(element)
        if length is not None:
            member_type = ArrayType(
                member_type, LiteralNode(length, PrimitiveType("int"))
            )
        members.append(StructMemberNode(member, member_type))
    return StructNode(name, members)


def factor_structs(ast, factor_struct, refuse):
    """The Metal library's factor structure to declare, unless ``ast`` declares it as the library does."""
    for struct in getattr(ast, "structs", None) or []:
        if struct.name != factor_struct:
            continue
        if not is_metal_library_struct(struct):
            refuse(
                f"the program declares a '{factor_struct}' other than the one the Metal library declares"
            )
        return []
    return [_library_struct(factor_struct)]


def compute_stage(name, body, variables, stage, threads=1):
    """The compute stage whose kernel ``name`` runs ``body`` on ``threads`` threads, in place of the hull ``stage``."""
    kernel = FunctionNode(name, PrimitiveType("void"), [], BlockNode(body))
    kernel.preserve_stage_entry_name = True
    sizes = {"local_size_x": threads, "local_size_y": 1, "local_size_z": 1}
    size = [
        AttributeNode(axis, [LiteralNode(count, PrimitiveType("int"))])
        for axis, count in sizes.items()
    ]
    return StageNode(
        ShaderStage.COMPUTE,
        kernel,
        local_variables=list(variables or []),
        local_functions=[],
        local_structs=[],
        execution_config={axis: str(count) for axis, count in sizes.items()},
        layout_qualifiers=[LayoutQualifierNode(size, direction="in")],
        local_cbuffers=list(getattr(stage, "local_cbuffers", None) or []),
    )
