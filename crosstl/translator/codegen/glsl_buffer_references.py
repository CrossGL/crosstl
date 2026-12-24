"""Buffer reference blocks in Vulkan GLSL output (GL_EXT_buffer_reference, :mod:`..semantics.buffer_references`)."""

from __future__ import annotations

import re

from ..ast import NamedType
from ..semantics.buffer_references import (
    BufferReferenceUnsupportedError,
    is_buffer_reference,
)
from .glsl_block_layout import declared_buffer_layout

__all__ = [
    "buffer_reference_block_head",
    "buffer_reference_forward_declarations",
    "finish_buffer_reference_program",
    "holds_buffer_references",
]

_EXTENSION = "GL_EXT_buffer_reference"
_MEMORY_QUALIFIERS = ("coherent", "volatile", "restrict", "readonly", "writeonly")


def buffer_reference_block_head(codegen, struct):
    """The head of the block ``struct`` declares, ``layout(buffer_reference, std430) buffer Node``, or ``None``."""
    if not is_buffer_reference(struct):
        return None
    if codegen.glsl_version_is_es(getattr(codegen, "current_glsl_version_line", None)):
        raise BufferReferenceUnsupportedError(struct.name, "gles")
    attributes = {
        str(attribute.name).lower(): attribute for attribute in struct.attributes
    }
    layouts = [
        "buffer_reference",
        declared_buffer_layout(struct.attributes) or "std430",
    ]
    alignment = list(attributes["buffer_reference"].arguments or [])
    if alignment:
        value = codegen.attribute_value_to_string(alignment[0])
        layouts.append(f"buffer_reference_align = {value}")
    qualifiers = [name for name in _MEMORY_QUALIFIERS if name in attributes]
    name = codegen.glsl_type_identifier_name(struct.name)
    return " ".join([f"layout({', '.join(layouts)})", *qualifiers, "buffer", name])


def buffer_reference_forward_declarations(codegen, structs):
    """Declarations of every reference type, whose blocks may name each other."""
    return "".join(
        f"layout(buffer_reference) buffer {codegen.glsl_type_identifier_name(struct.name)};\n"
        for struct in structs
        if is_buffer_reference(struct)
    )


def holds_buffer_references(codegen, struct, seen=()):
    """Whether a member of ``struct``, at any depth outside the blocks references name, is a buffer reference."""
    for member in getattr(struct, "members", None) or []:
        for node in member.walk():
            if not isinstance(node, NamedType) or node.name in seen:
                continue
            held = codegen.glsl_struct_node(node.name)
            if is_buffer_reference(held):
                return True
            if held is not None and holds_buffer_references(
                codegen, held, (*seen, node.name)
            ):
                return True
    return False


def finish_buffer_reference_program(code):
    """Add the extensions of the buffer reference blocks ``code`` declares, and name its built-ins as Vulkan does.

    Buffer references exist only in Vulkan GLSL, which has ``gl_VertexIndex`` and ``gl_InstanceIndex`` for OpenGL's
    ``gl_VertexID`` and ``gl_InstanceID + gl_BaseInstance`` (GL_KHR_vulkan_glsl).
    """
    if "layout(buffer_reference" not in code:
        return code
    code = re.sub(r"\bgl_VertexID\b", "gl_VertexIndex", code)
    code = re.sub(
        r"\(gl_InstanceID \+ gl_BaseInstance(ARB)?\)", "gl_InstanceIndex", code
    )
    base = "gl_BaseInstance" + ("ARB" if "gl_BaseInstanceARB" in code else "")
    code = re.sub(r"\bgl_InstanceID\b", f"(gl_InstanceIndex - {base})", code)
    needed = [_EXTENSION]
    if re.search(r"layout\(buffer_reference, scalar", code):
        needed.append("GL_EXT_scalar_block_layout")
    lines = "".join(
        f"#extension {name} : require\n"
        for name in needed
        if not re.search(rf"^#extension {name}2?\b", code, re.MULTILINE)
    )
    version, _, rest = code.partition("\n")
    return f"{version}\n{lines}{rest}" if lines else code
