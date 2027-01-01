"""Use integer storage for Boolean vectors in Slang structured buffers.

slangc maps Boolean structure fields to 32-bit integers, but a buffer whose entire element is a
Boolean vector can still acquire an array of OpTypeBool in the StorageBuffer storage class.
One field gives the compiler its normal conversion while keeping the original component
count, alignment and layout. A scalar Boolean already gets this conversion without a struct.
"""

from .hlsl_storage_array_elements import (
    HlslStorageArrayElements,
    _split_structured_buffer_type,
)

__all__ = ["SlangStorageElements"]


def _vector_buffer(resource_type):
    """The source vector, layout argument and descriptor suffix before inserting the wrapper."""
    if not isinstance(resource_type, str) or (
        "bool" not in resource_type and "bvec" not in resource_type
    ):
        return None
    parts = _split_structured_buffer_type(resource_type)
    if parts is None:
        return None
    prefix, kind, arguments, suffix = parts
    element, separator, layout = arguments.partition(",")
    vector = element.strip()
    if vector in {"bvec2", "bvec3", "bvec4"}:
        vector = "bool" + vector[-1]
    if vector not in {"bool2", "bool3", "bool4"}:
        return None
    return prefix + kind, vector, separator + layout, suffix


class SlangStorageElements(HlslStorageArrayElements):
    """Wrap arrays and Boolean vectors without changing the Slang value type."""

    def wrapped_resource_type(self, resource_type):
        parts = _vector_buffer(resource_type)
        if parts is None:
            return super().wrapped_resource_type(resource_type)
        resource, vector, layout, suffix = parts
        return f"{resource}<{self.wrapper_struct(vector)}{layout}>{suffix}"

    def is_wrapped_buffer_type(self, resource_type):
        parts = _vector_buffer(resource_type)
        if parts is None:
            return super().is_wrapped_buffer_type(resource_type)
        # Indexing a descriptor array first gives a buffer, not one of its elements.
        return not parts[3]

    def append_value(self, value, resource_type):
        parts = _vector_buffer(resource_type)
        if parts is None:
            return value
        return f"{self.wrapper_struct(parts[1])}({value})"

    def consumed_value(self, value, resource_type):
        return f"{value}.v" if _vector_buffer(resource_type) else value
