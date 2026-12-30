"""Buffer references (GL_EXT_buffer_reference): 64-bit addresses of blocks in device memory.

.. code-block:: glsl

    layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Node { vec4 v; Node next; };
    layout(push_constant) uniform P { Node head; };

A value of type ``Node`` is an address, and ``head.v`` reads the memory it points at. CrossGL marks the block's
structure, ``@buffer_reference(8) @buffer_layout(std430) @readonly struct Node { ... }``. Vulkan GLSL output writes the
block back, and SPIR-V, Slang, Metal, CUDA, HIP and OpenCL C read device memory through the address
(:mod:`.device_addresses`). Any other output would hold the block's bytes where the host stores an address, so
:func:`legalize_buffer_references` refuses it, and drops blocks that nothing uses.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import call_name
from .vulkan_hlsl import VULKAN_HLSL

__all__ = [
    "BufferReferenceUnsupportedError",
    "is_buffer_reference",
    "legalize_buffer_references",
]

_TARGETS = frozenset({"opengl", "glsl", "cgl", "crossgl"})
_ADDRESS_TARGETS = frozenset(
    {"vulkan", "spirv", "slang", "metal", "cuda", "hip", "opencl"}
)
# GLSL output computes with 32-bit numbers for 8- and 16-bit ones, so a block that holds these is read by address.
_NARROWED = frozenset({"opengl", "glsl"})
_NARROW_TYPE = re.compile(
    r"(?:min)?(?:u?int|float)(?:8|16|10|12)(?:_t)?\d?|[uif](?:8|16)(?:vec\d)?|half[\dx]*|u?short\d?|u?char\d?"
)


class BufferReferenceUnsupportedError(TranslationDiagnostic):
    """A buffer reference for a target whose generator cannot hold an address of device memory."""

    def __init__(self, name, target, *, source_location=None):
        self.source_location = source_location
        self.missing_capabilities = (f"{target}.buffer-reference",)
        super().__init__(
            f"'{name}' is a buffer reference, the 64-bit address of a block in device memory "
            f"(GL_EXT_buffer_reference), which {target} output cannot hold; Vulkan GLSL, SPIR-V, Slang, Metal, CUDA, HIP and OpenCL C output can",
            target=target,
            code=f"{CODE_PREFIX}{target}-buffer-reference-unsupported",
        )


def is_buffer_reference(struct) -> bool:
    """Whether ``struct`` is the block of a buffer reference type."""
    return isinstance(struct, A.StructNode) and any(
        str(getattr(attribute, "name", "")).lower() == "buffer_reference"
        for attribute in struct.attributes or []
    )


def _holds_narrow(program) -> bool:
    """Whether a block of a buffer reference holds an 8- or 16-bit number, at any depth of its structures."""
    structs = {struct.name: struct for struct in program.structs}
    waiting = [struct for struct in program.structs if is_buffer_reference(struct)]
    seen = set()
    while waiting:
        struct = waiting.pop()
        if struct.name in seen:
            continue
        seen.add(struct.name)
        for node in struct.walk():
            name = (
                str(getattr(node, "name", "")) if isinstance(node, A.TypeNode) else ""
            )
            if _NARROW_TYPE.fullmatch(name):
                return True
            if name in structs:
                waiting.append(structs[name])
    return False


def _is_laid_out_as_metal(program) -> bool:
    """Whether a block has MSL's layout, whose ``float3`` is longer than in any layout of GLSL."""
    return any(
        attribute.name == "buffer_layout"
        and getattr(attribute.arguments[0], "name", "") == "metal"
        for struct in program.structs
        if is_buffer_reference(struct)
        for attribute in struct.attributes
        if attribute.arguments
    )


def legalize_buffer_references(program, target) -> None:
    """Refuse the buffer references ``program`` uses for a ``target`` without them, and drop the unused ones."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return
    if target in _TARGETS and not (
        target in _NARROWED
        and (_holds_narrow(program) or _is_laid_out_as_metal(program))
    ):
        return
    names = {struct.name for struct in program.structs if is_buffer_reference(struct)}
    if not names:
        return
    own = {
        id(node)
        for struct in program.structs
        if struct.name in names
        for node in struct.walk()
    }
    for node in program.walk():
        if id(node) in own:
            continue
        if isinstance(node, A.NamedType):
            name = node.name
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
        else:
            continue
        if name in names:
            if target in _ADDRESS_TARGETS | _NARROWED or (
                target in ("directx", "hlsl") and program.annotations.get(VULKAN_HLSL)
            ):
                from .device_addresses import lower_buffer_references

                lower_buffer_references(program, target)
                return
            raise BufferReferenceUnsupportedError(
                name, target, source_location=getattr(node, "source_location", None)
            )
    program.structs = [s for s in program.structs if s.name not in names]
