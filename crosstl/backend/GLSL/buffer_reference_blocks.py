"""The CrossGL attributes of a GL_EXT_buffer_reference block.

``layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Node { ... };`` declares a type whose
values are addresses. CrossGL writes it as ``@buffer_reference(8) @buffer_layout(std430) @readonly struct Node``.
"""

__all__ = ["buffer_reference_attributes"]

_MEMORY_QUALIFIERS = ("readonly", "writeonly", "coherent", "volatile", "restrict")
_LAYOUTS = ("std140", "std430", "scalar")


def buffer_reference_attributes(codegen, struct):
    """The attribute prefix of ``struct``, empty unless it is a buffer reference block."""
    layout = getattr(struct, "interface_layout", None) or {}
    layout = {str(key).lower(): value for key, value in layout.items()}
    if "buffer_reference" not in layout:
        return ""
    # An address is a multiple of 16 bytes unless the block says otherwise (GL_EXT_buffer_reference).
    alignment = layout.get("buffer_reference_align")
    alignment = (
        "" if alignment is None else f"({codegen.layout_value_to_string(alignment)})"
    )
    packing = next((name for name in _LAYOUTS if name in layout), "std430")
    qualifiers = {str(q).lower() for q in struct.interface_qualifiers or []}
    attributes = [f"@buffer_reference{alignment}", f"@buffer_layout({packing})"]
    attributes += [f"@{name}" for name in _MEMORY_QUALIFIERS if name in qualifiers]
    return " ".join(attributes) + " "
