"""Imageblocks, pixel data types and raster order groups of structure members in Metal output.

An imageblock is the memory a tile-based GPU keeps for the pixels of one tile (Metal Shading Language Specification,
"Imageblocks"). CrossGL keeps Metal's own spelling of it: a tile function takes an ``imageblock<T>`` or
``imageblock<T, imageblock_layout_explicit>`` and calls its member functions, a fragment function takes a structure
marked ``@imageblock_data`` or returns one in a member marked so, and a member of such a structure names the group
that orders its accesses with ``@raster_order_group(n)`` and the format it is stored in with ``@pixel_format(f)``.

- A structure with explicit layout is storage and no stage interface, so its arrays and matrices stay whole and its
  members take no ``[[user(...)]]`` keys (:func:`metal_imageblock_layout_struct_names`).
- Metal declares ``ushort2`` pixel coordinates and converts no vector type to another implicitly, so any other
  coordinate is converted (:func:`metal_imageblock_method_call`).
- ``@pixel_format(rgba8unorm)`` on a ``half4`` member is MSL's ``rgba8unorm<half4>``, which takes four bytes and
  rounds each component to 1/255.
"""

from __future__ import annotations

import re

from ..ast import FunctionNode, MemberAccessNode, StructNode
from ..refusals import MetalRefusal
from .metal_member_attributes import attach_member_attributes

__all__ = [
    "IMAGEBLOCK_DATA",
    "IMAGEBLOCK_MEMBER_ATTRIBUTES",
    "metal_attachment_imageblock_struct_names",
    "metal_imageblock_layout_struct_names",
    "metal_imageblock_method_call",
    "metal_imageblock_method_result_type",
    "metal_pixel_format_type",
    "metal_raster_order_group_suffix",
    "with_raster_order_group",
]

PIXEL_FORMAT = "pixel_format"
RASTER_ORDER_GROUP = "raster_order_group"
IMAGEBLOCK_DATA = "imageblock_data"
# Attributes that qualify a member's storage or accesses and are never its semantic.
IMAGEBLOCK_MEMBER_ATTRIBUTES = frozenset({PIXEL_FORMAT, RASTER_ORDER_GROUP})

_IMAGEBLOCK_RE = re.compile(
    r"(?:metal::)?imageblock\s*<\s*(?P<struct>[A-Za-z_]\w*)\s*"
    r"(?:,\s*(?:metal::)?imageblock_layout_(?P<layout>explicit|implicit)\s*)?>"
)
# The pixel data types of MSL and the vector width of the value each stores.
_PIXEL_FORMAT_WIDTHS = {
    **{f"r{bits}{kind}": 1 for bits in (8, 16) for kind in ("unorm", "snorm")},
    **{f"rg{bits}{kind}": 2 for bits in (8, 16) for kind in ("unorm", "snorm")},
    **{f"rgba{bits}{kind}": 4 for bits in (8, 16) for kind in ("unorm", "snorm")},
    "srgba8unorm": 4,
    "rgb10a2": 4,
    "rg11b10f": 3,
    "rgb9e5": 3,
}
# Member functions: the position of the pixel coordinate and the result type; None for the structure itself.
_METHODS = {
    "read": (0, None),
    "write": (1, "void"),
    "data": (0, "pointer"),
    "get_num_colors": (0, "ushort"),
    "get_color_coverage_mask": (0, "ushort"),
    "get_width": (None, "ushort"),
    "get_height": (None, "ushort"),
    "get_num_samples": (None, "ushort"),
}


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or ():
        if str(getattr(attribute, "name", "") or "").lower() == name:
            return attribute
    return None


def _attribute_argument(generator, node, name):
    attribute = _attribute(node, name)
    if attribute is None:
        return None
    arguments = getattr(attribute, "arguments", None) or ()
    if len(arguments) != 1:
        raise MetalRefusal(
            f"@{name} on '{getattr(node, 'name', '?')}' takes one argument"
        )
    argument = arguments[0]
    text = getattr(argument, "name", None) or getattr(argument, "value", argument)
    return str(text)


def _imageblock_parts(type_text):
    match = _IMAGEBLOCK_RE.fullmatch(str(type_text or "").strip())
    return None if match is None else (match.group("struct"), match.group("layout"))


def _functions(program):
    yield from getattr(program, "functions", None) or ()
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        if isinstance(stage, FunctionNode):
            yield stage
            continue
        if getattr(stage, "entry_point", None) is not None:
            yield stage.entry_point
        yield from getattr(stage, "local_functions", None) or ()


def metal_imageblock_layout_struct_names(generator, program, structs):
    """The structures that lay out an explicit imageblock of ``program``."""

    def type_text(node):
        raw = getattr(node, "param_type", None) or getattr(node, "member_type", None)
        raw = raw or getattr(node, "vtype", None)
        return str(generator.type_name_string(raw) or "")

    names = set()
    for function in _functions(program):
        for parameter in getattr(function, "parameters", None) or ():
            text = type_text(parameter)
            parts = _imageblock_parts(text)
            if parts is not None and parts[1] == "explicit":
                names.add(parts[0])
            elif _attribute(parameter, IMAGEBLOCK_DATA) is not None:
                names.add(text)
    for struct in structs or ():
        if isinstance(struct, StructNode):
            for member in struct.members or ():
                if _attribute(member, IMAGEBLOCK_DATA) is not None:
                    names.add(type_text(member))
    return names


def metal_attachment_imageblock_struct_names(generator, program):
    """The structures that imageblocks with implicit layout, one member per colour attachment, are made of.

    A member at ``location = n`` is attachment ``n`` in them, ``[[color(n)]]``. ``imageblock<T>`` names no layout and
    is implicit when the members of ``T`` name attachments, which explicit ones never do by location.
    """
    names = set()
    for function in _functions(program):
        for parameter in getattr(function, "parameters", None) or ():
            raw = getattr(parameter, "param_type", None) or getattr(
                parameter, "vtype", None
            )
            parts = _imageblock_parts(generator.type_name_string(raw))
            if parts is not None and parts[1] != "explicit":
                names.add(parts[0])
    return names


def metal_pixel_format_type(generator, member, type_text):
    """``type_text`` as the MSL pixel data type that ``@pixel_format`` on ``member`` names, or unchanged."""
    pixel_format = _attribute_argument(generator, member, PIXEL_FORMAT)
    if pixel_format is None:
        return type_text
    base, bracket, extent = str(type_text).partition("[")
    base = base.strip()
    width = re.fullmatch(r"(?:half|float)([234]?)", base)
    if width is None or int(width.group(1) or 1) != _PIXEL_FORMAT_WIDTHS.get(
        pixel_format
    ):
        raise MetalRefusal(
            f"Metal has no pixel data type {pixel_format}<{base}> for struct member "
            f"'{getattr(member, 'name', '?')}'"
        )
    return f"{pixel_format}<{base}>{bracket}{extent}"


def metal_raster_order_group_suffix(generator, node):
    """The ``[[raster_order_group(n)]]`` that ``@raster_order_group(n)`` on ``node`` states, or ``""``."""
    group = _attribute_argument(generator, node, RASTER_ORDER_GROUP)
    return "" if group is None else f" [[{RASTER_ORDER_GROUP}({group})]]"


def with_raster_order_group(generator, member, declaration):
    """The structure member line ``declaration`` with its raster order group, which precedes an array extent."""
    suffix = metal_raster_order_group_suffix(generator, member)
    if not suffix:
        return declaration
    body = declaration.rstrip()
    trailing = declaration[len(body) :]
    return (
        attach_member_attributes(body[:-1], getattr(member, "name", None), suffix)
        + ";"
        + trailing
    )


def _imageblock_call(generator, function):
    if not isinstance(function, MemberAccessNode):
        return None
    receiver = getattr(function, "object_expr", None) or getattr(
        function, "object", None
    )
    parts = _imageblock_parts(
        generator.type_name_string(generator.expression_result_type(receiver))
    )
    return None if parts is None else (receiver, function.member, parts)


def metal_imageblock_method_call(generator, function, arguments):
    """The Metal call of an imageblock member function, or ``None`` for any other callee."""
    call = _imageblock_call(generator, function)
    if call is None:
        return None
    receiver, method, _ = call
    if method not in _METHODS:
        raise MetalRefusal(
            f"imageblock member function '{method}' has no Metal lowering"
        )
    coordinate = _METHODS[method][0]
    rendered = []
    for index, argument in enumerate(arguments):
        text = generator.generate_expression(argument)
        if index == coordinate and not text.startswith("ushort2("):
            text = f"ushort2({text})"
        rendered.append(text)
    return f"{generator.generate_expression(receiver)}.{method}({', '.join(rendered)})"


def metal_imageblock_method_result_type(generator, function):
    """The type of an imageblock member function call, or ``None`` for any other callee."""
    call = _imageblock_call(generator, function)
    if call is None or call[1] not in _METHODS:
        return None
    struct = call[2][0]
    result = _METHODS[call[1]][1]
    if result is None:
        return struct
    return f"{struct}*" if result == "pointer" else result
