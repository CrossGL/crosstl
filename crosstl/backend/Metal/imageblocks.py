"""Metal imageblocks and pixel data types read as CrossGL.

A tile function reads and writes the memory a tile-based GPU keeps for its pixels through an ``imageblock<T>``
argument (Metal Shading Language Specification, "Imageblocks"). No other target has that memory, so CrossGL keeps
the type and the calls of its member functions as Metal spells them, and
:mod:`crosstl.translator.semantics.imageblocks` refuses a program that uses them for another target.

A structure member can be stored in a pixel data type, such as ``rgba8unorm<half4>``: the value is a ``half4`` and
the storage is four bytes, each component rounded to 1/255. CrossGL writes the value type with
``@pixel_format(rgba8unorm)``. Anywhere but in a structure member CrossGL has no place for the format, so a pointer
to such values or a variable of the type is refused instead of being read with the wrong stride or precision.
"""

from __future__ import annotations

import re

from .MetalAst import VariableNode

__all__ = [
    "has_imageblocks",
    "import_imageblock_call",
    "imageblock_call_metal_type",
    "pixel_format_annotation",
    "refuse_pixel_data_value",
]

# The member functions CrossGL carries, with the type of the result; None is the imageblock's structure.
_METHODS = {
    "read": None,
    "write": "void",
    "data": "pointer",
    "get_num_colors": "ushort",
    "get_color_coverage_mask": "ushort",
    "get_width": "ushort",
    "get_height": "ushort",
    "get_num_samples": "ushort",
}
_DATA_RATE = re.compile(r"(?:::)?(?:metal::)?(imageblock_data_rate::\w+)")
_QUALIFIERS = re.compile(
    r"\b(?:const|volatile|device|constant|threadgroup_imageblock|threadgroup|thread)\b"
)


def has_imageblocks(ast):
    """Whether a function of ``ast`` takes an imageblock, or a pointer into one."""
    return any(
        "imageblock" in f"{parameter.vtype} {' '.join(map(str, parameter.qualifiers))}"
        for function in ast.functions or []
        for parameter in function.params or []
    )


def _imageblock_struct(codegen, expr):
    """The structure of the imageblock value ``expr``, or None for a value of another type."""
    if not isinstance(expr, VariableNode):
        # An imageblock is a function argument, never an element or a member.
        return None
    text = codegen.expression_metal_type(expr)
    if not text or "imageblock" not in str(codegen.resolve_type_alias(text)):
        return None
    base, arguments = codegen.generic_type_parts(codegen.resolve_type_alias(text))
    if base not in {"imageblock", "metal::imageblock"} or not arguments:
        return None
    return arguments[0].strip()


def _data_rate(argument):
    """The ``imageblock_data_rate`` enumerator ``argument`` names, which CrossGL spells as Metal does, or None."""
    match = _DATA_RATE.fullmatch(str(getattr(argument, "name", "") or ""))
    return None if match is None else match.group(1)


def import_imageblock_call(codegen, expr, is_main=False):
    """CrossGL for a call of an imageblock member function, or None for any other method call."""
    if _imageblock_struct(codegen, expr.object) is None:
        return None
    if expr.method not in _METHODS:
        return codegen.refuse_import(
            f"imageblock {expr.method}(): CrossGL has no form of this imageblock member function"
        )
    receiver = codegen.generate_postfix_operand(expr.object, is_main)
    arguments = ", ".join(
        _data_rate(argument) or codegen.generate_expression(argument, is_main)
        for argument in expr.args
    )
    return f"{receiver}.{expr.method}({arguments})"


def imageblock_call_metal_type(codegen, expr):
    """The MSL type of a call of an imageblock member function, or None for any other method call."""
    if expr.method not in _METHODS:
        return None
    struct = _imageblock_struct(codegen, expr.object)
    if struct is None:
        return None
    result = _METHODS[expr.method]
    if result == "pointer":
        return f"threadgroup_imageblock {struct}*"
    return struct if result is None else result


def _pixel_format(codegen, node):
    text = _QUALIFIERS.sub("", str(getattr(node, "vtype", None) or "")).strip()
    if not text:
        return None
    text = str(codegen.resolve_type_alias(text)).strip()
    base = re.sub(r"[\s*&]+$|\s*\[.*$", "", text)
    if codegen.pixel_data_payload_type(base) is None:
        return None
    return codegen.generic_type_parts(base)[0].rsplit("::", 1)[-1]


def pixel_format_annotation(codegen, member):
    """The ``@pixel_format(...)`` of a structure member stored in a pixel data type, or an empty string."""
    pixel_format = _pixel_format(codegen, member)
    if pixel_format is None:
        return ""
    if "*" in str(member.vtype) or "&" in str(member.vtype):
        refuse_pixel_data_value(codegen, member, "member")
        return ""
    return f" @pixel_format({pixel_format})"


def refuse_pixel_data_value(codegen, node, role):
    """Refuse a declaration, other than of a structure member, whose type is a pixel data type."""
    if _pixel_format(codegen, node) is not None:
        codegen.refuse_import(
            f"{role} '{getattr(node, 'name', None)}' of type '{node.vtype}': CrossGL states a pixel storage format "
            "only on structure members"
        )
