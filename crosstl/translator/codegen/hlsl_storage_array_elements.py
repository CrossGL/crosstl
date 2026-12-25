"""Wrapper structs for HLSL and Slang structured buffers whose element type is an array.

Neither DXC nor slangc accepts a C-style array directly inside ``StructuredBuffer<T>`` or
``RWStructuredBuffer<T>`` (for example, ``StructuredBuffer<float[8]>``). Wrapping the element
array in a one-field struct (``struct CrossGLStorageArray_float_8 { float v[8]; };``) keeps the
resource typed as a structured buffer and turns each element access ``a[i]`` into ``a[i].v``.
"""

from __future__ import annotations

import re
from hashlib import sha256

from .array_utils import (
    format_c_style_array_declaration,
    split_array_type_suffix,
)

__all__ = ["HlslStorageArrayElements"]

_STRUCTURED_BUFFER_KINDS = frozenset(
    {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "RasterizerOrderedStructuredBuffer",
        "AppendStructuredBuffer",
        "ConsumeStructuredBuffer",
    }
)
_INDEXABLE_STRUCTURED_BUFFER_KINDS = frozenset(
    {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "RasterizerOrderedStructuredBuffer",
    }
)


def _split_structured_buffer_type(type_name):
    """Return ``(prefix, kind, element_type, outer_suffix)`` for a structured buffer type, or ``None``."""
    if not isinstance(type_name, str):
        return None
    text = type_name.strip()
    if "<" not in text:
        return None
    base_resource, outer_suffix = split_array_type_suffix(text)
    if not base_resource.endswith(">"):
        return None
    open_angle = base_resource.find("<")
    head = base_resource[:open_angle]
    element_type = base_resource[open_angle + 1 : -1].strip()
    if not element_type:
        return None
    parts = head.rsplit(None, 1)
    if len(parts) == 2:
        prefix = f"{parts[0]} "
        kind = parts[1]
    else:
        prefix = ""
        kind = head
    if kind not in _STRUCTURED_BUFFER_KINDS:
        return None
    return prefix, kind, element_type, outer_suffix


class HlslStorageArrayElements:
    """Wrap array-typed structured buffer elements in a helper struct for HLSL and Slang."""

    def __init__(self, codegen):
        self.codegen = codegen
        # Mapped array element type text -> wrapper struct name.
        self.wrapper_structs = {}
        # Wrapper struct name -> mapped array element type text.
        self.struct_names = {}

    def _unique_name(self, mapped_element_type):
        codegen = self.codegen
        sanitized = re.sub(r"\W+", "_", mapped_element_type).strip("_")
        base = f"CrossGLStorageArray_{sanitized}"
        taken = set(getattr(codegen, "structs_by_name", {}) or {})
        taken.update(getattr(codegen, "user_struct_names", set()) or set())
        taken.update(getattr(codegen, "function_return_types", {}) or {})
        taken.update(self.struct_names.keys())
        if base in taken:
            digest = sha256(mapped_element_type.encode("utf-8")).hexdigest()[:8]
            base = f"{base}_{digest}"
        return base

    def wrapper_struct(self, element_type):
        """Return the wrapper struct name for sized array element type ``element_type``."""
        mapped = str(self.codegen.map_type(element_type)).strip()
        existing = self.wrapper_structs.get(mapped)
        if existing is not None:
            return existing
        name = self._unique_name(mapped)
        self.wrapper_structs[mapped] = name
        self.struct_names[name] = mapped
        return name

    def wrapped_resource_type(self, resource_type):
        """Replace an array element inside a structured buffer type with its wrapper struct."""
        parts = _split_structured_buffer_type(resource_type)
        if parts is None:
            return resource_type
        prefix, kind, element_type, outer_suffix = parts
        _elem_base, elem_suffix = split_array_type_suffix(element_type)
        if not elem_suffix:
            return resource_type
        if "[]" in re.sub(r"\s+", "", elem_suffix):
            message = (
                f"structured buffer element '{element_type}' is an unsized array "
                "and cannot be represented as a fixed-size structured buffer element"
            )
            return self.codegen.refuse_lowering(message, resource_type)
        struct_name = self.wrapper_struct(element_type)
        return f"{prefix}{kind}<{struct_name}>{outer_suffix}"

    def is_wrapped_buffer_type(self, resource_type):
        """Whether ``resource_type`` is an indexable structured buffer whose elements are wrapped arrays."""
        parts = _split_structured_buffer_type(resource_type)
        if parts is None:
            return False
        _prefix, kind, element_type, outer_suffix = parts
        if outer_suffix or kind not in _INDEXABLE_STRUCTURED_BUFFER_KINDS:
            return False
        if element_type in self.struct_names:
            return True
        _elem_base, elem_suffix = split_array_type_suffix(element_type)
        return bool(elem_suffix)

    def element(self, rendered, resource_type):
        """``rendered``, an element of a buffer of ``resource_type``, as the array it wraps."""
        wrapped = self.is_wrapped_buffer_type(
            self.codegen.type_name_string(resource_type)
        )
        return f"{rendered}.v" if wrapped else rendered

    def declarations(self):
        """Wrapper struct definitions emitted before global resource declarations."""
        if not self.wrapper_structs:
            return ""
        code = ""
        for mapped_element_type, struct_name in sorted(
            self.wrapper_structs.items(), key=lambda item: item[1]
        ):
            member = format_c_style_array_declaration(mapped_element_type, "v")
            code += f"struct {struct_name}\n{{\n    {member};\n}};\n\n"
        return code
