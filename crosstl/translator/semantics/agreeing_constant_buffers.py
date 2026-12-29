"""HLSL's ``ConstantBuffer<T>`` whose members lie where the target's own constant buffer puts them.

HLSL source declares every ``ConstantBuffer<T>`` with HLSL's packing (``@ buffer_layout(hlsl_cbuffer)``), and a target
with other rules reads such a buffer from a block that keeps its bytes (:mod:`.constant_buffer_layouts`). For most
structures the two rules agree: ``struct Camera { float4x4 view; float4 eye; };`` has the same bytes under std140 and in
Metal. :func:`release_agreeing_constant_buffers` removes the attribute from those buffers, so that the target declares
them in its own form, with the source's name: ``constant Camera& camera [[buffer(0)]]``. HLSL output packs them so
without it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.glsl_block_layout import (
    METAL_LAYOUT,
    STD140_LAYOUT,
    declared_buffer_layout,
)
from ..codegen.glsl_hlsl_cbuffer import holds_narrow_scalar, layout_scalar_offsets
from ..codegen.hlsl_buffer_layout import (
    BUFFER_LAYOUT_ATTRIBUTE,
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
)
from .constant_buffer_targets import WIDENING_TARGETS
from .constant_buffers import constant_buffer_element
from .member_placements import _element_struct, _Structs, _variables

__all__ = ["release_agreeing_constant_buffers"]

# The layout of each target's own constant buffer, and whether its declaration states the offsets of the members.
_NATIVE = {
    "directx": (HLSL_CBUFFER_LAYOUT, False),
    "hlsl": (HLSL_CBUFFER_LAYOUT, False),
    "metal": (METAL_LAYOUT, False),
    "opengl": (STD140_LAYOUT, False),
    "glsl": (STD140_LAYOUT, False),
    "webgl": (STD140_LAYOUT, False),
    "gles": (STD140_LAYOUT, False),
    "slang": (STD140_LAYOUT, False),
    "wgsl": (STD140_LAYOUT, False),
    "vulkan": (STD140_LAYOUT, True),
    "spirv": (STD140_LAYOUT, True),
    "rust": (STD140_LAYOUT, True),
    "opencl": (STD140_LAYOUT, True),
}


def _agree(structs, struct, native, widens):
    """Whether HLSL's packing and the target's ``native`` layout put each scalar of ``struct`` at the same byte.

    A target that ``widens`` declares a member of 8 or 16 bits as one of 32 bits, at other bytes.
    """
    if native[0] == HLSL_CBUFFER_LAYOUT:
        return True
    if widens and holds_narrow_scalar(
        structs.layout_type(struct.name, struct.members, False)
    ):
        return False
    declared, own = (
        layout_scalar_offsets(
            structs.layout_type(struct.name, struct.members, placed), layout
        )
        for layout, placed in ((HLSL_CBUFFER_LAYOUT, True), native)
    )
    return declared == own


def release_agreeing_constant_buffers(program, target) -> int:
    """Remove HLSL's packing from the constant buffers of ``program`` that ``target`` lays out alike; returns how many."""
    target = str(target or "").lower()
    native = _NATIVE.get(target)
    if native is None or not isinstance(program, A.ShaderNode):
        return 0
    structs = _Structs(program)
    released = 0
    for variable in _variables(program):
        if constant_buffer_element(getattr(variable, "var_type", None)) is None:
            continue
        attributes = variable.attributes or []
        if declared_buffer_layout(attributes) != HLSL_CBUFFER_LAYOUT:
            continue
        struct = _element_struct(structs, variable)
        if struct is None:
            continue
        try:
            agree = _agree(structs, struct, native, target in WIDENING_TARGETS)
        except HlslLayoutError:
            continue
        if agree:
            variable.attributes = [
                attribute
                for attribute in attributes
                if str(attribute.name).lower() != BUFFER_LAYOUT_ATTRIBUTE
            ]
            released += 1
    return released
