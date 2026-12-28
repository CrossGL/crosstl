"""CrossGL forms of Slang's core-module casts and of its no-op marker functions.

Slang's core module (``core.meta.slang``, Slang v2026.20) declares:

* ``T bit_cast<T, U>(U value)``: the bits of ``value`` read as ``T``, which has the same size;
* ``T reinterpret<T, U>(U value)``: ``value`` reinterpreted as ``T``, which for scalars and vectors of one size is the
  same bit cast;
* ``T floatCast<T, U>(U val)``: a conversion between two floating-point types;
* ``void unused<T>(inout T)`` and ``void unmodified<T>(out T)``: empty functions that only silence slangc's warnings
  about an unused value or an ``out`` parameter that is never written.

The importer writes a bit cast between 32-bit scalars or vectors of the same length as GLSL's
``floatBitsToInt``/``floatBitsToUint``/``intBitsToFloat``/``uintBitsToFloat``, as a conversion between ``int`` and
``uint`` (which keeps the two's-complement bits), and as the value itself between equal types; every other bit cast
between scalars and vectors as CrossGL's ``as_type<T>``, which the translator resolves with the type of the operand; a
float conversion as a CrossGL constructor; and the marker functions as no statement at all. A bit cast between types of
different sizes and a cast of a structure are refused.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    BinaryOpNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    UnaryOpNode,
    VariableNode,
)
from ..import_refusals import SlangImportRefused
from .slang_pointers import converted_value, pointee
from .slang_type_names import split_arguments

__all__ = [
    "SLANG_MARKER_FUNCTIONS",
    "UNSIGNED_BIT_QUERIES",
    "integer_result_type",
    "crossgl_slang_cast_call",
    "is_slang_marker_statement",
    "operand_type",
]

# The empty core-module functions that only silence a warning.
SLANG_MARKER_FUNCTIONS = frozenset({"unused", "unmodified"})

UNSIGNED_BIT_QUERIES = frozenset({"countbits", "firstbithigh", "firstbitlow"})

_CAST_CALL = re.compile(r"^(bit_cast|reinterpret|floatCast)\s*<\s*(.+?)\s*>$")
_SCALARS = {
    "float": "float",
    "float32_t": "float",
    "half": "half",
    "float16_t": "half",
    "double": "double",
    "float64_t": "double",
    "int": "int",
    "int32_t": "int",
    "uint": "uint",
    "uint32_t": "uint",
    "bool": "bool",
    "int16_t": "int16_t",
    "uint16_t": "uint16_t",
    "int64_t": "int64_t",
    "uint64_t": "uint64_t",
    "int8_t": "int8_t",
    "uint8_t": "uint8_t",
}
_SCALAR_BITS = {"float": 32, "half": 16, "double": 64, "int": 32, "uint": 32}
_CROSSGL_VECTORS = {
    "vec": "float",
    "dvec": "double",
    "ivec": "int",
    "uvec": "uint",
    "bvec": "bool",
    "f16vec": "half",
    "i8vec": "int8_t",
    "u8vec": "uint8_t",
    "i16vec": "int16_t",
    "u16vec": "uint16_t",
    "i64vec": "int64_t",
    "u64vec": "uint64_t",
}
_GENERIC_VECTOR = re.compile(r"^vector\s*<\s*(\w+)\s*,\s*([1-4])\s*>$")
_SIZED_VECTOR = re.compile(r"^([a-z]+(?:\d+_t)?)([1-4])$")
# The GLSL bit casts between 32-bit floats and integers, by (source scalar, target scalar).
_BIT_CASTS = {
    ("float", "int"): "floatBitsToInt",
    ("float", "uint"): "floatBitsToUint",
    ("int", "float"): "intBitsToFloat",
    ("uint", "float"): "uintBitsToFloat",
}
_FLOAT_SCALARS = frozenset({"float", "half", "double"})
# Unary operators without an effect: sign, negation, logical and bitwise not.
_PURE_UNARY_OPERATORS = frozenset({"+", "-", "!", "~"})
# Resources whose element ``r[i]`` has the type of their one generic argument.
_ELEMENT_CONTAINERS = frozenset(
    {"StructuredBuffer", "RWStructuredBuffer", "Buffer", "RWBuffer"}
)


def slang_value_shape(type_name):
    """``(scalar, count)`` of a Slang or CrossGL scalar or vector type, with ``count`` 1 for a scalar, else ``None``."""
    text = re.sub(r"\s+", " ", str(type_name or "")).strip()
    if text in _SCALARS:
        return _SCALARS[text], 1
    generic = _GENERIC_VECTOR.fullmatch(text)
    if generic and generic.group(1) in _SCALARS:
        return _SCALARS[generic.group(1)], int(generic.group(2))
    sized = _SIZED_VECTOR.fullmatch(text)
    if sized and sized.group(1) in _SCALARS:
        return _SCALARS[sized.group(1)], int(sized.group(2))
    for prefix, scalar in _CROSSGL_VECTORS.items():
        if re.fullmatch(rf"{prefix}[2-4]", text):
            return scalar, int(text[-1])
    return None


def operand_type(codegen, expr):
    """The Slang type of a cast operand, or ``None`` when the importer does not know it.

    An element of a structured or typed buffer has the buffer's element type, and a swizzle of a vector has the
    swizzle's type. The importer records an array variable by its element type, so an index into a vector-typed
    variable could be a component or an array element; that case is unknown rather than guessed.
    """
    if isinstance(expr, ArrayAccessNode):
        container = operand_type(codegen, expr.array)
        if container is None:
            return None
        base = str(container).split("<", 1)[0].strip()
        arguments = codegen.generic_type_arguments(container)
        if base in _ELEMENT_CONTAINERS and len(arguments) == 1:
            return arguments[0].strip()
        shape = slang_value_shape(container)
        # Only an array of scalars is indexed to a scalar; nothing else is certain.
        return container if shape is not None and shape[1] == 1 else None
    if isinstance(expr, MemberAccessNode):
        object_type = operand_type(codegen, expr.object)
        shape = slang_value_shape(object_type)
        if shape is not None and shape[1] > 1:
            return codegen.vector_swizzle_type(object_type, expr.member)
    return codegen.expression_type(expr)


def _loaded_type(codegen, operand):
    """Result of a supported Slang buffer load, including Load2 through Load4."""
    container = codegen.buffer_resource_expression_type(operand.object)
    base = codegen.resource_type_base(container)
    if base in codegen.BYTE_ADDRESS_BUFFER_RESOURCE_TYPES:
        method = re.fullmatch(r"Load([234]?)", str(operand.method))
        if method:
            return "uint" + method.group(1)
    if base in _ELEMENT_CONTAINERS and operand.method == "Load":
        args = codegen.generic_type_arguments(container)
        if len(args) == 1:
            return args[0]
    return None


def integer_result_type(codegen, operand):
    """The 32-bit integer type with one component for each operand component."""
    typed = codegen.matrix_value_type(operand)
    if typed is not None:
        if typed[1]:
            return None
        kind = typed[0]
    elif isinstance(operand, MethodCallNode):
        kind = _loaded_type(codegen, operand)
    elif isinstance(operand, FunctionCallNode):
        name, qualified = codegen.canonical_function_call_name(operand.name)
        if not qualified and name in codegen.user_function_names:
            return None
        if name in {"asuint", "asint", "reversebits"} and len(operand.args) == 1:
            return integer_result_type(codegen, operand.args[0])
        kind = name
    else:
        kind = operand_type(codegen, operand)
    shape = slang_value_shape(codegen.resolve_type_alias(kind))
    if shape is None:
        return None
    return "uint" if shape[1] == 1 else f"uint{shape[1]}"


def crossgl_slang_cast_call(codegen, function_name, args, rendered_args):
    """The CrossGL form of a bit query or explicit Slang cast, else ``None``.

    ``codegen`` is the Slang importer, whose ``expression_type`` gives the operand's Slang type. A cast the importer
    cannot write exactly raises :class:`SlangImportRefused`.
    """
    if function_name in UNSIGNED_BIT_QUERIES and len(args) == 1:
        # CrossGL's bitCount/findLSB/findMSB return signed integers. The
        # enclosing operator must see the unsigned result even before assignment.
        result = integer_result_type(codegen, args[0])
        if not result:
            raise SlangImportRefused(
                [
                    f"Slang {function_name} requires a known scalar or vector operand width"
                ]
            )
        intrinsic = codegen.function_map[function_name]
        return f"{codegen.map_type(result)}({intrinsic}({rendered_args[0]}))"
    match = _CAST_CALL.fullmatch(str(function_name).strip())
    if match is None or len(args) != 1:
        return None
    kind, target_text = match.groups()
    # ``reinterpret<uint, float>(value)`` may name the type of the value as well.
    target_text, *given = split_arguments(target_text)
    if pointee(target_text) or pointee(operand_type(codegen, args[0])):
        return converted_value(codegen.map_type(target_text), rendered_args[0])
    target = slang_value_shape(target_text)
    operand = operand_type(codegen, args[0]) or (given or [None])[0]
    source = slang_value_shape(operand)
    value = rendered_args[0]
    construct = f"Slang {kind}<{target_text}>"
    unknown = source is None and operand is None and kind != "floatCast"
    if target is None or (source is None and not unknown):
        raise SlangImportRefused(
            [
                f"{construct}: CrossTL writes a cast only between scalars or vectors whose types it knows, and "
                f"the operand '{value}' is not one"
            ]
        )
    if kind == "floatCast":
        if target[0] not in _FLOAT_SCALARS or source[0] not in _FLOAT_SCALARS:
            raise SlangImportRefused(
                [f"{construct}: floatCast converts between floating-point types"]
            )
        if source[1] != target[1]:
            raise SlangImportRefused(
                [f"{construct}: the operand has {source[1]} components"]
            )
        return (
            value if source == target else f"{codegen.map_type(target_text)}({value})"
        )
    if "bool" in (target[0], source and source[0]):
        raise SlangImportRefused([f"{construct}: a bool has no bits to read"])
    if not unknown and _size(source) != _size(target):
        raise SlangImportRefused(
            [
                f"{construct}: the operand has {_size(source)} bits and the result {_size(target)}"
            ]
        )
    if source == target:
        return value
    if not unknown and source[1] == target[1]:
        pair = (source[0], target[0])
        if pair in _BIT_CASTS:
            return f"{_BIT_CASTS[pair]}({value})"
        if source[1] == 1 and pair in _WIDE_AND_NARROW_BIT_CASTS:
            return _WIDE_AND_NARROW_BIT_CASTS[pair].format(value)
        if set(pair) == {"int", "uint"}:
            # A conversion between int and uint keeps the two's-complement bits, as the bit cast does.
            return f"{codegen.map_type(target_text)}({value})"
    return f"as_type<{codegen.map_type(target_text)}>({value})"


def _size(shape):
    """The bits of a value of ``shape``."""
    scalar, count = shape
    named = re.search(r"\d+", scalar)
    return count * (int(named[0]) if named else _SCALAR_BITS[scalar])


# The bit casts of one 16- or 64-bit value, by (source scalar, target scalar).
_WIDE_AND_NARROW_BIT_CASTS = {
    ("double", "int64_t"): "doubleBitsToInt64({})",
    ("double", "uint64_t"): "doubleBitsToUint64({})",
    ("int64_t", "double"): "int64BitsToDouble({})",
    ("uint64_t", "double"): "uint64BitsToDouble({})",
    ("half", "int16_t"): "int16_t(packHalf2x16(vec2({}, 0.0)))",
    ("half", "uint16_t"): "uint16_t(packHalf2x16(vec2({}, 0.0)))",
    ("int16_t", "half"): "half(unpackHalf2x16(uint({})).x)",
    ("uint16_t", "half"): "half(unpackHalf2x16(uint({})).x)",
    ("int64_t", "uint64_t"): "uint64_t({})",
    ("uint64_t", "int64_t"): "int64_t({})",
    ("int16_t", "uint16_t"): "uint16_t({})",
    ("uint16_t", "int16_t"): "int16_t({})",
}


def _has_effects(expr):
    """Whether evaluating ``expr`` could have an effect: a call, an assignment, or an increment or decrement."""
    if isinstance(expr, (str, int, float)) or expr is None:
        return False
    if isinstance(expr, VariableNode):
        return False
    if isinstance(expr, ArrayAccessNode):
        return _has_effects(expr.array) or _has_effects(expr.index)
    if isinstance(expr, MemberAccessNode):
        return _has_effects(expr.object)
    if isinstance(expr, BinaryOpNode):
        return _has_effects(expr.left) or _has_effects(expr.right)
    if isinstance(expr, UnaryOpNode):
        # The parser names increments and decrements PRE_/POST_INCREMENT and PRE_/POST_DECREMENT.
        return expr.op not in _PURE_UNARY_OPERATORS or _has_effects(expr.operand)
    return True


def is_slang_marker_statement(stmt, user_function_names):
    """Whether ``stmt`` is a call of ``unused`` or ``unmodified``, which writes no CrossGL statement.

    An argument whose evaluation could have an effect is refused rather than dropped.
    """
    if not isinstance(stmt, FunctionCallNode):
        return False
    name = str(stmt.name).strip()
    if name in ("__requireCapability", "__requireTargetExtension"):
        # Statements about the targets the function may be compiled for, which compute nothing. The generators name
        # the extensions that their output needs.
        return True
    if name not in SLANG_MARKER_FUNCTIONS or name in user_function_names:
        return False
    if len(stmt.args) != 1 or _has_effects(stmt.args[0]):
        raise SlangImportRefused(
            [
                f"Slang {name}(...): CrossTL drops this empty marker function only for one argument "
                "that is a variable, an element or a member"
            ]
        )
    return True
