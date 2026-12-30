"""Typed and value-deduced byte-address buffer accesses, imported as CrossGL word accesses.

CrossGL's byte-address accesses move 32-bit words: ``buffer_load(b, a)`` to ``buffer_load4`` return ``uint`` to
``uvec4``, and ``buffer_store(b, a, v)`` to ``buffer_store4`` store ``uint`` words. HLSL has two more forms:

- the templated ``Load<T>(a)`` and ``Store<T>(a, v)`` (HLSL 2018, Shader Model 6.2 for 16-bit ``T``), which move
  ``sizeof(T)`` bytes as they are, with no value conversion;
- ``Store(a, v)`` without a template argument, which deduces ``T`` from ``v``: DXC stores the bits of a ``float``
  value (``bufferStore.f32``), every component of a ``float4`` value, and ``1`` for ``true``. ``Store2`` to
  ``Store4`` take ``uint`` vectors, so their values convert numerically.

Dropping the template argument, as the importer did, turned ``Load<float>(a)`` into a numeric conversion of the
word and ``Load<float4>(a)`` into one word, so every target read different values. This module writes a 32-bit
scalar or vector ``T`` of ``float``, ``int``, ``uint`` or ``bool`` components as word accesses of ``T``'s width
plus a bit cast: ``Load<float4>(a)`` is ``uintBitsToFloat(buffer_load4(b, a))``, ``Store(a, f)`` for a ``float f``
is ``buffer_store(b, a, floatBitsToUint(f))``. A ``bool`` is stored as ``0u`` or ``1u`` and loaded as the word
compared with zero, as DXC does. A structure goes through a helper function
(:mod:`~crosstl.backend.DirectX.byte_address_structs`), and so does a ``T`` of 64-bit components, each of which is
two words with the low one first, or of 16-bit components (:mod:`~crosstl.backend.DirectX.byte_address_narrow`). A long
vector (Shader Model 6.9) moves with ``coopVecLoad`` and ``coopVecStore``. Other ``T`` (matrices, arrays) and stored
values whose type is not known are refused.
"""

from __future__ import annotations

import re

from ..common_ast import BinaryOpNode, FunctionCallNode, TernaryOpNode, UnaryOpNode
from .min_precision_storage import child_values, stored_type_name

__all__ = [
    "byte_address_method_expression",
    "typed_load",
    "wide_shape",
    "word_shape",
    "word_store",
]

_FAMILIES = {
    "float": "float",
    "int": "int",
    "uint": "uint",
    "bool": "bool",
    "dword": "uint",
}
_VECTOR = re.compile(r"(float|int|uint|bool|dword)([1-4])?")
_TEMPLATE_VECTOR = re.compile(
    r"vector\s*<\s*(float|int|uint|bool|dword)\s*,\s*([1-4])\s*>"
)
_PREFIXES = {"float": "", "int": "i", "uint": "u", "bool": "b"}


def word_shape(raw_type):
    """``(component family, lanes)`` of a 32-bit scalar or vector HLSL type, or ``None``."""
    text = str(raw_type or "").strip()
    match = _VECTOR.fullmatch(text) or _TEMPLATE_VECTOR.fullmatch(text)
    if match is None:
        return None
    return _FAMILIES[match.group(1)], int(match.group(2) or 1)


_WIDE_VECTOR = re.compile(r"(u?int64_t|double)([1-4])?")
_WIDE_TEMPLATE_VECTOR = re.compile(r"vector\s*<\s*(u?int64_t|double)\s*,\s*([1-4])\s*>")


def wide_shape(raw_type):
    """``(component type, lanes)`` of a 64-bit scalar or vector HLSL type, or ``None``."""
    text = str(raw_type or "").strip()
    match = _WIDE_VECTOR.fullmatch(text) or _WIDE_TEMPLATE_VECTOR.fullmatch(text)
    return None if match is None else (match.group(1), int(match.group(2) or 1))


# HLSL intrinsics whose result shape the importer does not track, for deducing a stored value's type.
_BITCASTS = {"asuint": "uint", "asint": "int", "asfloat": "float"}
# The intrinsics that join the elements of a vector, or whose value is a vector of ``bool``.
_JOINING = frozenset({"all", "any", "dot", "isfinite", "isinf", "isnan"})
_UINT_LANES = frozenset({"f32tof16", "countbits"})
_FLOAT_LANES = frozenset({"f16tof32"})
_UINT_SCALARS = frozenset(
    {
        "WaveGetLaneIndex",
        "WaveGetLaneCount",
        "WaveActiveCountBits",
        "WavePrefixCountBits",
    }
)
_FIRST_ARGUMENT = frozenset(
    {
        "abs",
        "reversebits",
        "saturate",
        "WaveReadLaneFirst",
        "WaveReadLaneAt",
        "WaveActiveSum",
        "WaveActiveProduct",
        "WaveActiveMin",
        "WaveActiveMax",
        "WaveActiveBitAnd",
        "WaveActiveBitOr",
        "WaveActiveBitXor",
        "WavePrefixSum",
        "WavePrefixProduct",
        "QuadReadAcrossX",
        "QuadReadAcrossY",
        "QuadReadAcrossDiagonal",
        "QuadReadLaneAt",
    }
)
_SAME_ARGUMENTS = frozenset({"min", "max", "clamp"})
_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!=", "&&", "||"})
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "&", "|", "^"})
_SHIFTS = frozenset({"<<", ">>"})
# Usual arithmetic conversions between 32-bit families: bool promotes to int, int converts to uint.
_RANK = {"bool": 0, "int": 1, "uint": 2, "float": 3}


def _combined_lanes(left, right):
    if left == right or right == 1:
        return left
    return right if left == 1 else None


def _intrinsic_shape(importer, name, arguments):
    shapes = [_value_shape(importer, argument) for argument in arguments]
    if name in _UINT_SCALARS:
        return ("uint", 1)
    if not shapes or shapes[0] is None:
        return None
    lanes = shapes[0][1]
    if name in _BITCASTS and len(shapes) == 1:
        return (_BITCASTS[name], lanes)
    if name in _UINT_LANES and len(shapes) == 1:
        return ("uint", lanes)
    if name in _FLOAT_LANES and len(shapes) == 1:
        return ("float", lanes)
    if name in _FIRST_ARGUMENT:
        return shapes[0]
    if name in _SAME_ARGUMENTS and all(shape == shapes[0] for shape in shapes):
        return shapes[0]
    return None


def _binary_shape(importer, expression):
    operator = importer.binary_operator_text(expression.op)
    left = _value_shape(importer, expression.left)
    right = _value_shape(importer, expression.right)
    if left is None or right is None:
        return None
    lanes = _combined_lanes(left[1], right[1])
    if lanes is None:
        return None
    if operator in _COMPARISONS:
        return ("bool", lanes)
    if operator in _SHIFTS:
        family = "int" if left[0] == "bool" else left[0]
        return None if family == "float" else (family, lanes)
    if operator in _ARITHMETIC:
        family = max(left[0], right[0], key=_RANK.__getitem__)
        return ("int" if family == "bool" else family, lanes)
    return None


def _raw_type(importer, expression):
    return importer.resolve_integer_alias(
        importer.expression_value_raw_type(expression)
    )


def _computes_in_minimum_precision(importer, expression):
    """Whether a value may have fewer bits than the ones it is stored with."""
    if isinstance(expression, (list, tuple)):
        parts = expression
    elif expression is None or isinstance(expression, (bool, int, float)):
        return False
    else:
        # A variable may be a plain name here.
        name = _raw_type(importer, expression)
        if name != stored_type_name(name):
            return True
        parts = () if isinstance(expression, str) else child_values(expression)
    return any(_computes_in_minimum_precision(importer, part) for part in parts)


def _value_shape(importer, expression):
    """``(family, lanes)`` of a stored value, for ``Store(a, v)``, which moves the bytes of ``v``'s type."""
    shape = word_shape(stored_type_name(_raw_type(importer, expression)))
    if shape is not None:
        return shape
    if isinstance(expression, FunctionCallNode) and isinstance(expression.name, str):
        name = importer.normalize_hlsl_intrinsic_name(expression.name)
        if name in getattr(importer, "source_functions", {}):
            return None
        return _intrinsic_shape(importer, name, list(expression.args or []))
    if isinstance(expression, BinaryOpNode):
        return _binary_shape(importer, expression)
    if isinstance(expression, TernaryOpNode):
        true_shape = _value_shape(importer, expression.true_expr)
        false_shape = _value_shape(importer, expression.false_expr)
        return true_shape if true_shape == false_shape else None
    if isinstance(expression, UnaryOpNode):
        if importer.binary_operator_text(expression.op) == "!":
            operand = _value_shape(importer, expression.operand)
            return None if operand is None else ("bool", operand[1])
        return _value_shape(importer, expression.operand)
    return None


def _long_vector(importer, raw_type):
    """The CrossGL type of ``raw_type`` and its element count, if it is a vector longer than 4 whose bytes load."""
    text = importer.canonical_composite_type(str(raw_type or ""))
    if not re.match(r"vector\s*<", text):
        return None
    mapped = importer.long_vector_type("vector", text[text.index("<") + 1 : -1])
    match = re.fullmatch(r"CoopVec<(\w+),(\d+)>", mapped or "")
    if match is None or int(match.group(2)) <= 4 or match.group(1) == "bool":
        return None
    return mapped, f"{match.group(2)}, {match.group(1)}"


def _long_vector_value(importer, expression):
    """The HLSL type of ``expression``, where it is a long vector that an operator or intrinsic computes."""
    raw_type = importer.canonical_composite_type(
        str(_raw_type(importer, expression) or "")
    )
    if raw_type:
        return raw_type if _long_vector(importer, raw_type) else None
    if isinstance(expression, FunctionCallNode) and isinstance(expression.name, str):
        name = importer.normalize_hlsl_intrinsic_name(expression.name)
        arguments = list(expression.args or [])
        if name in getattr(importer, "source_functions", {}) or name in _JOINING:
            return None
        if name == "select":
            arguments = arguments[1:]
        found = _first_long_vector(importer, arguments)
        if found is not None and name in _BITCASTS:
            return re.sub(r"<\s*\w+", f"<{_BITCASTS[name]}", found)
        return found
    if isinstance(expression, BinaryOpNode):
        if importer.binary_operator_text(expression.op) in _COMPARISONS:
            return None
        return _first_long_vector(importer, [expression.left, expression.right])
    if isinstance(expression, TernaryOpNode):
        branches = [expression.true_expr, expression.false_expr]
        return _first_long_vector(importer, branches)
    if isinstance(expression, UnaryOpNode):
        if importer.binary_operator_text(expression.op) == "!":
            return None
        return _long_vector_value(importer, expression.operand)
    return None


def _first_long_vector(importer, expressions):
    found = (_long_vector_value(importer, expression) for expression in expressions)
    return next((raw_type for raw_type in found if raw_type), None)


def _crossgl_type(family, lanes):
    return family if lanes == 1 else f"{_PREFIXES[family]}vec{lanes}"


def _suffix(lanes):
    return "" if lanes == 1 else str(lanes)


def typed_load(shape, buffer, address):
    family, lanes = shape
    if family == "double":
        return f"packDouble2x32(buffer_load2({buffer}, {address}))"
    if family in ("uint64_t", "int64_t"):
        bits = f"packUint2x32(buffer_load2({buffer}, {address}))"
        return bits if family == "uint64_t" else f"int64_t({bits})"
    words = f"buffer_load{_suffix(lanes)}({buffer}, {address})"
    if family == "uint":
        return words
    if family == "float":
        return f"uintBitsToFloat({words})"
    # int keeps the bits; bool is the word compared with zero.
    return f"{_crossgl_type(family, lanes)}({words})"


def word_store(shape, buffer, address, value, value_shape):
    family, lanes = shape
    if family == "double":
        return f"buffer_store2({buffer}, {address}, uvec2(unpackDouble2x32({value})))"
    if family in ("uint64_t", "int64_t"):
        bits = value if family == "uint64_t" else f"uint64_t({value})"
        return f"buffer_store2({buffer}, {address}, unpackUint2x32({bits}))"
    converted = (
        value if value_shape == shape else f"{_crossgl_type(family, lanes)}({value})"
    )
    if family == "uint":
        payload = converted
    elif family == "float":
        payload = f"floatBitsToUint({converted})"
    else:
        payload = f"{_crossgl_type('uint', lanes)}({converted})"
    return f"buffer_store{_suffix(lanes)}({buffer}, {address}, {payload})"


def byte_address_method_expression(
    importer, member, buffer, rendered_args, raw_args, resource_type
):
    """CrossGL for ``Load<T>``, ``Store<T>`` or a value-deduced ``Store``; ``None`` for the plain word forms.

    ``importer`` is the DirectX importer, which resolves types and records refusals.
    """
    if not importer.is_byte_address_buffer_type(resource_type):
        return None
    base = importer.templated_method_base(member)
    if base not in ("Load", "Store"):
        return None
    template = importer.first_template_argument(member) if "<" in member else None
    if template is not None:
        template = importer.resolve_integer_alias(template)
    if base == "Load":
        if template is None:
            return None
        shape = word_shape(template)
        if shape is None and len(rendered_args) == 1:
            loaded = importer.byte_address_struct_access(
                "load", template, buffer, rendered_args
            )
            if loaded is not None:
                return loaded
        long_vector = _long_vector(importer, template)
        if long_vector is not None and len(rendered_args) == 1:
            arguments = f"{buffer}, {rendered_args[0]}"
            return f"coopVecLoad<{long_vector[1]}>({arguments})"
        if shape is None:
            return importer.refuse_import(
                f"DirectX ByteAddressBuffer Load<{template}>: only scalar and vector types and structures of "
                "them are imported, from buffers that are global variables",
                f"buffer_load({buffer}, 0u)",
            )
        if len(rendered_args) != 1:
            if shape == ("uint", 1):
                return None
            return importer.refuse_import(
                f"DirectX ByteAddressBuffer Load<{template}> with a tiled-resource status output"
            )
        return typed_load(shape, buffer, rendered_args[0])

    if len(rendered_args) != 2:
        return None
    value_shape = _value_shape(importer, raw_args[1])
    shape = word_shape(template) if template is not None else value_shape
    if _computes_in_minimum_precision(importer, raw_args[1]):
        value_shape = None
    if shape == ("uint", 1) and value_shape == shape:
        return None
    if shape is None:
        stored_type = importer.expression_value_raw_type(raw_args[1])
        if template is None and not stored_type:
            stored_type = _long_vector_value(importer, raw_args[1])
        long_vector = _long_vector(importer, template or stored_type)
        if long_vector is not None and value_shape is None:
            value = f"{long_vector[0]}({rendered_args[1]})"
            return f"coopVecStore({value}, {buffer}, {rendered_args[0]})"
        stored = importer.byte_address_struct_access(
            "store",
            template or stored_type,
            buffer,
            rendered_args,
        )
        if stored is not None:
            return stored
        if template is not None:
            described = f"Store<{template}>"
        else:
            described = f"Store of a {stored_type or 'value of unknown type'}"
        return importer.refuse_import(
            f"DirectX ByteAddressBuffer {described}: Store moves the bytes of its value's type, and only "
            "scalar and vector types and structures of them are imported, into buffers that are global variables",
            f"buffer_store({buffer}, {rendered_args[0]}, 0u)",
        )
    return word_store(shape, buffer, rendered_args[0], rendered_args[1], value_shape)
