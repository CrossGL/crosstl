"""Vulkan's input attachments in Slang, ``SubpassInput<T>`` and ``SubpassInputMS<T>``, as CrossGL's ``subpassInput``.

``x.SubpassLoad()`` and ``x.SubpassLoad(sample)`` are ``subpassLoad``, which returns four components, so a read of
``SubpassInput<float2>`` gets a swizzle. CrossGL spells the types as GL_KHR_vulkan_glsl does.
"""

from __future__ import annotations

from .slang_type_names import split_generic, vector_parts

__all__ = ["subpass_input_type", "subpass_load_call"]


def _attachment(type_name):
    """``(CrossGL type, components of a read)`` of a subpass input, else ``None``."""
    base, arguments = split_generic(type_name)
    if base not in ("SubpassInput", "SubpassInputMS"):
        return None
    element = arguments[0] if arguments else "float4"
    scalar, size = vector_parts(element) or (element, 1)
    prefix = {"int": "i", "uint": "u"}.get(scalar, "")
    return f"{prefix}subpassInput{'MS' if base.endswith('MS') else ''}", int(size)


def subpass_input_type(type_name):
    attachment = _attachment(type_name)
    return None if attachment is None else attachment[0]


def subpass_load_call(converter, call, rendered_object, is_main=False):
    """The CrossGL read for the method call ``x.SubpassLoad(...)`` of a subpass input, else ``None``."""
    if call.method != "SubpassLoad":
        return None
    typed = converter.matrix_value_type(call.object)
    attachment = _attachment(typed[0]) if typed is not None else None
    if attachment is None:
        return None
    operands = [converter.generate_expression(item, is_main) for item in call.args]
    size = attachment[1]
    narrowing = "" if size == 4 else "." + "xyz"[:size]
    return f"subpassLoad({', '.join([rendered_object, *operands])}){narrowing}"
