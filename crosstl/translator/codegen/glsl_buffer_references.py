"""Buffer reference blocks in Vulkan GLSL output (GL_EXT_buffer_reference, :mod:`..semantics.buffer_references`)."""

from __future__ import annotations

import re

from ..ast import ArrayAccessNode, MemberAccessNode, NamedType
from ..semantics.buffer_references import (
    BufferReferenceUnsupportedError,
    is_buffer_reference,
)
from .buffer_member_layout import member_explicit_offset
from .glsl_block_layout import declared_buffer_layout, member_explicit_alignment

__all__ = [
    "behind_buffer_reference",
    "buffer_reference_block_head",
    "buffer_reference_forward_declarations",
    "finish_buffer_reference_program",
    "holds_buffer_references",
    "place_buffer_reference_member",
]

_EXTENSION = "GL_EXT_buffer_reference"
_MEMORY_QUALIFIERS = ("coherent", "volatile", "restrict", "readonly", "writeonly")


def behind_buffer_reference(codegen, expression):
    """Whether ``expression`` is memory a reference points at, which is not the memory that holds the reference."""
    while isinstance(expression, (MemberAccessNode, ArrayAccessNode)):
        if isinstance(expression, MemberAccessNode):
            expression = expression.object
            held = codegen.glsl_struct_node(codegen.expression_result_type(expression))
            if is_buffer_reference(held):
                return True
        else:
            expression = expression.array
    return False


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


def place_buffer_reference_member(member, declaration):
    """``declaration`` with the offset and alignment the member of a block states (GLSL 4.60 section 4.4.5)."""
    placed = {
        "offset": member_explicit_offset(member),
        "align": member_explicit_alignment(member),
    }
    layout = ", ".join(f"{name} = {n}" for name, n in placed.items() if n is not None)
    if not layout:
        return declaration
    text = declaration.lstrip()
    indent = declaration[: len(declaration) - len(text)]
    return f"{indent}layout({layout}) {text}"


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
    # The names of Slang pointers, whose references are stepped (:mod:`..semantics.device_pointers`).
    needed = [_EXTENSION + ("2" if "cgl_pointer_" in code else "")]
    if re.search(r"layout\(buffer_reference, scalar", code):
        needed.append("GL_EXT_scalar_block_layout")
    if re.search(r"\buvec2\b", code):  # the two words of an address
        needed.append("GL_EXT_buffer_reference_uvec2")
    lines = "".join(
        f"#extension {name} : require\n"
        for name in needed
        if not re.search(rf"^#extension {name}2?\b", code, re.MULTILINE)
    )
    version, _, rest = code.partition("\n")
    return f"{version}\n{lines}{rest}" if lines else code
