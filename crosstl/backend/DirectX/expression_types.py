"""The HLSL types of source expressions, for deducing the arguments of a template a call does not spell.

A type is its HLSL spelling with ``vector<T, N>`` and ``matrix<T, R, C>`` written ``TN`` and ``TRxC``, and an array
type is that spelling with its dimensions (``("float3", (4,))``). An expression whose type is not known here gives
``None``; the caller then refuses the deduction instead of guessing.
"""

from __future__ import annotations

import re

from ..common_ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    TernaryOpNode,
    TextureSampleNode,
    UnaryOpNode,
    VectorConstructorNode,
)
from .buffer_pointers import is_buffer_pointer, pointed_type
from .DirectxAst import FloatLiteral, IntegerLiteral
from .function_templates import split_templated_name

__all__ = [
    "SCALAR_TYPES",
    "ExpressionTypes",
    "is_untyped_literal",
    "numeric_shape",
    "numeric_type",
]

# In the order of the usual arithmetic conversions: the later of two operand types is the result's.
_CONVERSION_ORDER = (
    "bool",
    "min12int",
    "min16int",
    "min16uint",
    "int16_t",
    "uint16_t",
    "int",
    "uint",
    "int64_t",
    "uint64_t",
    "min10float",
    "min16float",
    "float16_t",
    "half",
    "float",
    "double",
)
_SPELLINGS = {
    "dword": "uint",
    "unsigned int": "uint",
    "unsigned": "uint",
    "int32_t": "int",
    "uint32_t": "uint",
    "float32_t": "float",
    "float64_t": "double",
}
SCALAR_TYPES = frozenset(_CONVERSION_ORDER) | frozenset(_SPELLINGS)
_FLOATING = frozenset(_CONVERSION_ORDER[_CONVERSION_ORDER.index("min10float") :])
_NUMERIC = re.compile(
    r"(?P<scalar>"
    + "|".join(sorted(map(re.escape, SCALAR_TYPES), key=len, reverse=True))
    + r")(?:(?P<first>[1-4])(?:x(?P<second>[1-4]))?)?"
)
_LONG_NUMERIC = re.compile(
    r"(?P<form>vector|matrix)\s*<\s*(?P<scalar>[\w ]+?)\s*,\s*(?P<first>[1-4])\s*"
    r"(?:,\s*(?P<second>[1-4])\s*)?>"
)
_MATRIX_ELEMENT = re.compile(r"_(?:m[0-3][0-3]|[1-4][1-4])")

_COMPARISONS = frozenset({"<", ">", "<=", ">=", "==", "!=", "&&", "||"})
_FIRST_ARGUMENT = frozenset(
    "abs ceil floor round trunc frac sign saturate sqrt rsqrt rcp exp exp2 log log2 log10 sin cos tan asin acos atan "
    "sinh cosh tanh degrees radians normalize ddx ddy ddx_coarse ddx_fine ddy_coarse ddy_fine fwidth reversebits "
    "countbits firstbithigh firstbitlow NonUniformResourceIndex WaveReadLaneFirst WaveReadLaneAt WaveActiveSum "
    "WaveActiveProduct WaveActiveMin WaveActiveMax WaveActiveBitAnd WaveActiveBitOr WaveActiveBitXor WavePrefixSum "
    "WavePrefixProduct QuadReadLaneAt QuadReadAcrossX QuadReadAcrossY QuadReadAcrossDiagonal".split()
)
_ALL_ARGUMENTS = frozenset(
    "min max clamp lerp pow step smoothstep fmod atan2 mad fma ldexp reflect faceforward".split()
)
_FLOATING_RESULTS = frozenset(
    "ceil floor round trunc frac saturate sqrt rsqrt rcp exp exp2 log log2 log10 sin cos tan asin acos atan sinh cosh "
    "tanh degrees radians normalize lerp pow smoothstep atan2".split()
)
_ELEMENT_RESULTS = frozenset({"dot", "length", "distance", "determinant"})
_REINTERPRETATIONS = {
    "asfloat": "float",
    "asint": "int",
    "asuint": "uint",
    "asfloat16": "float16_t",
    "asint16": "int16_t",
    "asuint16": "uint16_t",
    "f16tof32": "float",
    "f32tof16": "uint",
    "isnan": "bool",
    "isinf": "bool",
    "isfinite": "bool",
}
_ELEMENT_BUFFERS = frozenset(
    "StructuredBuffer RWStructuredBuffer RasterizerOrderedStructuredBuffer AppendStructuredBuffer "
    "ConsumeStructuredBuffer Buffer RWBuffer RasterizerOrderedBuffer Texture1D Texture1DArray Texture2D "
    "Texture2DArray Texture2DMS Texture2DMSArray Texture3D TextureCube TextureCubeArray RWTexture1D RWTexture1DArray "
    "RWTexture2D RWTexture2DArray RWTexture3D RasterizerOrderedTexture1D RasterizerOrderedTexture2D "
    "RasterizerOrderedTexture3D ConstantBuffer TextureBuffer InputPatch OutputPatch".split()
)
_ELEMENT_METHODS = frozenset(
    {"Load", "Consume", "Sample", "SampleLevel", "SampleBias", "SampleGrad"}
)


def raw_buffer_load_type(name):
    """The type that ``vk::RawBufferLoad<T>`` reads, ``uint`` without ``T``; ``None`` for another function."""
    match = re.fullmatch(r"vk::RawBufferLoad(?:\s*<\s*(.+?)\s*>)?", str(name))
    return match and (match[1] or "uint")


def numeric_shape(type_name):
    """``("float", (3,))`` for ``float3`` or ``vector<float, 3>``, ``None`` for a type that is not numeric."""
    text = str(type_name or "").strip()
    match = _NUMERIC.fullmatch(text)
    if match is None:
        match = _LONG_NUMERIC.fullmatch(text)
        if match is None or match["scalar"] not in SCALAR_TYPES:
            return None
        if (match["form"] == "matrix") != (match["second"] is not None):
            return None
    dims = tuple(int(size) for size in (match["first"], match["second"]) if size)
    scalar = match["scalar"]
    return (_SPELLINGS[scalar] if scalar in _SPELLINGS else scalar), dims


def numeric_type(scalar, dims):
    """The HLSL spelling of a scalar, vector or matrix: ``float2x3`` for ``("float", (2, 3))``."""
    if dims == (1,):
        return f"vector<{scalar}, 1>"
    return scalar + "x".join(str(size) for size in dims)


def _operand_shape(left, right):
    """The dimensions of a componentwise operation; HLSL truncates the larger of two vectors."""
    if not left or not right:
        return left or right
    if len(left) != len(right):
        return None
    return tuple(min(pair) for pair in zip(left, right))


# Intrinsics that give literals a literal result: ``max(1, 2)`` has no type of its own either.
_LITERAL_CALLS = frozenset({"abs", "clamp", "max", "min"})


def is_untyped_literal(node, suffixes=False):
    """Whether ``node`` is made of literals without a suffix, which take the type of the operand beside them.

    With ``suffixes`` the literals can have one, so ``-0.1f`` is one too.
    """
    if isinstance(node, UnaryOpNode):
        return node.op in {"+", "-", "~"} and is_untyped_literal(node.operand, suffixes)
    if isinstance(node, BinaryOpNode):
        if node.op in _COMPARISONS or node.op == ",":
            return False
        operands = [node.left, node.right]
    elif isinstance(node, TernaryOpNode):
        operands = [node.true_expr, node.false_expr]
    elif isinstance(node, FunctionCallNode):
        if node.name not in _LITERAL_CALLS:
            return False
        operands = node.args
    else:
        return type(node) in (int, float) or (
            suffixes and isinstance(node, (FloatLiteral, IntegerLiteral))
        )
    return all(is_untyped_literal(operand, suffixes) for operand in operands)


class ExpressionTypes:
    """Infers types from ``program``, which answers for the program's own structures and functions.

    ``program`` has ``struct_member(type, name)`` and ``method_result(type, name, arguments)``, ``function_result(
    name, arguments)`` and ``scoped_value(name)``, each giving a type pair or ``None``, and ``canonical(type)``.
    """

    def __init__(self, program):
        self.program = program

    def infer(self, node, env):
        """The ``(type, dimensions)`` of ``node`` in ``env``, a mapping of names to such pairs, else ``None``."""
        if isinstance(node, bool):
            return "bool", ()
        if isinstance(node, (FloatLiteral, IntegerLiteral)):
            return node.source_type, ()
        if isinstance(node, int):
            return "int", ()
        if isinstance(node, float):
            return "float", ()
        if isinstance(node, str):
            return env.get(node) or self.program.scoped_value(node)
        method = getattr(self, f"_infer_{type(node).__name__}", None)
        return method(node, env) if method is not None else None

    def value(self, node, env):
        """The type of ``node`` when it is not an array, else ``None``."""
        found = self.infer(node, env)
        return found[0] if found is not None and not found[1] else None

    def _named(self, type_name):
        return self.program.canonical(type_name), ()

    def _infer_VectorConstructorNode(self, node: VectorConstructorNode, env):
        return self._named(node.type_name)

    def _infer_CastNode(self, node: CastNode, env):
        return self._named(node.target_type)

    def _infer_UnaryOpNode(self, node: UnaryOpNode, env):
        operand = self.value(node.operand, env)
        if operand is None:
            return None
        if node.op == "!":
            shape = numeric_shape(operand)
            return (numeric_type("bool", shape[1]), ()) if shape else None
        return operand, ()

    def _infer_AssignmentNode(self, node: AssignmentNode, env):
        return self.infer(node.left, env)

    def _infer_TernaryOpNode(self, node: TernaryOpNode, env):
        return self._combined(node.true_expr, node.false_expr, env)

    def _infer_BinaryOpNode(self, node: BinaryOpNode, env):
        if node.op == ",":
            return self.infer(node.right, env)
        left = self.value(node.left, env)
        if left is not None and numeric_shape(left) is None:
            return self.program.method_result(left, f"operator{node.op}", [node.right])
        if node.op in {"<<", ">>"}:
            return (left, ()) if left is not None else None
        combined = self._combined(node.left, node.right, env)
        if combined is None:
            return None
        if node.op in _COMPARISONS:
            return numeric_type("bool", numeric_shape(combined[0])[1]), ()
        scalar, dims = numeric_shape(combined[0])
        return numeric_type("int" if scalar == "bool" else scalar, dims), ()

    def _combined(self, left, right, env):
        """The common type of two operands, by the usual arithmetic conversions."""
        first, second = self.value(left, env), self.value(right, env)
        if first is None or second is None:
            return None
        if first == second:
            return first, ()
        a, b = numeric_shape(first), numeric_shape(second)
        if a is None or b is None:
            return None
        dims = _operand_shape(a[1], b[1])
        if dims is None:
            return None
        both_floating = a[0] in _FLOATING and b[0] in _FLOATING
        # An unsuffixed literal takes the type of an operand of its own kind.
        if is_untyped_literal(left) and (both_floating or a[0] == "int"):
            if b[0] != "bool":
                return numeric_type(b[0], dims), ()
        if is_untyped_literal(right) and (both_floating or b[0] == "int"):
            if a[0] != "bool":
                return numeric_type(a[0], dims), ()
        scalar = max(a[0], b[0], key=_CONVERSION_ORDER.index)
        return numeric_type(scalar, dims), ()

    def _infer_MemberAccessNode(self, node: MemberAccessNode, env):
        owner = self.value(node.object, env)
        if owner is None:
            return None
        shape = numeric_shape(owner)
        if shape is None:
            return self.program.struct_member(owner, node.member)
        scalar, dims = shape
        if len(dims) == 2:
            count = len(_MATRIX_ELEMENT.findall(node.member))
        else:
            count = len(node.member)
        return numeric_type(scalar, (count,) if count > 1 else ()), ()

    def _infer_ArrayAccessNode(self, node: ArrayAccessNode, env):
        found = self.infer(node.array, env)
        if found is None:
            return None
        type_name, array = found
        if array:
            return type_name, array[1:]
        shape = numeric_shape(type_name)
        if shape is not None:
            scalar, dims = shape
            return (numeric_type(scalar, dims[1:]), ()) if dims else None
        return self._element(type_name) or self.program.method_result(
            type_name, "operator[]", [node.index]
        )

    def _element(self, type_name):
        """The element type of a buffer or texture."""
        base, arguments = split_templated_name(type_name)
        if base is None:
            # ``Texture2D`` without an argument is ``Texture2D<float4>``.
            return ("float4", ()) if type_name.strip() in _ELEMENT_BUFFERS else None
        if base not in _ELEMENT_BUFFERS or not arguments:
            return None
        return self._named(arguments[0])

    def _infer_TextureSampleNode(self, node: TextureSampleNode, env):
        texture = self.value(node.texture, env)
        return self._element(texture) if texture is not None else None

    def _infer_FunctionCallNode(self, node: FunctionCallNode, env):
        if isinstance(node.name, MemberAccessNode):
            return self._method_call(node.name, node.args, env)
        if not isinstance(node.name, str):
            return None
        name, arguments = node.name, node.args
        found = self.program.function_result(name, arguments)
        if found is not None:
            return found
        if raw_buffer_load_type(name) is not None:
            return self._named(raw_buffer_load_type(name))
        if name in {"any", "all", "WaveIsFirstLane", "WaveActiveAnyTrue"}:
            return "bool", ()
        if name in {"sizeof", "WaveGetLaneIndex", "WaveGetLaneCount"}:
            return "uint", ()
        if name == "mul" and len(arguments) == 2:
            return self._product(arguments, env)
        if name in _ALL_ARGUMENTS:
            return self._componentwise(name, arguments, env)
        value = self.value(arguments[0], env) if arguments else None
        shape = numeric_shape(value) if value is not None else None
        if shape is None:
            return None
        scalar, dims = shape
        if name in _FIRST_ARGUMENT:
            if name in _FLOATING_RESULTS and scalar not in _FLOATING:
                scalar = "float"
            return numeric_type(scalar, dims), ()
        if name in _ELEMENT_RESULTS:
            return scalar if scalar in _FLOATING or name == "dot" else "float", ()
        if name in _REINTERPRETATIONS and len(arguments) == 1:
            return numeric_type(_REINTERPRETATIONS[name], dims), ()
        if name == "cross":
            return numeric_type(scalar, (3,)), ()
        if name == "transpose":
            return numeric_type(scalar, dims[::-1]), ()
        if name in {"select", "and", "or"}:
            if name != "select":
                return numeric_type("bool", dims), ()
            return self._combined(arguments[1], arguments[2], env)
        return None

    def _componentwise(self, name, arguments, env):
        result, dims = None, ()
        for argument in arguments:
            shape = numeric_shape(self.value(argument, env))
            if shape is None:
                return None
            dims = _operand_shape(dims, shape[1])
            if dims is None:
                return None
            if is_untyped_literal(argument) and result is not None:
                if shape[0] == "int" or result in _FLOATING:
                    continue
            if result is None or _CONVERSION_ORDER.index(
                shape[0]
            ) > _CONVERSION_ORDER.index(result):
                result = shape[0]
        if name in _FLOATING_RESULTS and result not in _FLOATING:
            result = "float"
        return (numeric_type(result, dims), ()) if result is not None else None

    def _product(self, arguments, env):
        shapes = [numeric_shape(self.value(argument, env)) for argument in arguments]
        if None in shapes:
            return None
        (left, a), (right, b) = shapes
        scalar = max(left, right, key=_CONVERSION_ORDER.index)
        if not a or not b:
            dims = a or b
        elif len(a) == len(b) == 1:
            dims = ()
        else:
            dims = a[:-1] + b[1:]
        return numeric_type(scalar, dims), ()

    def _method_call(self, callee, arguments, env):
        owner = self.value(callee.object, env)
        if owner is None:
            return None
        if callee.member == "Get" and is_buffer_pointer(owner):
            return self._named(pointed_type(owner))
        found = self.program.method_result(owner, callee.member, arguments)
        if found is not None:
            return found
        base, _ = split_templated_name(owner)
        if (base or owner).endswith("ByteAddressBuffer"):
            method, loaded = split_templated_name(callee.member)
            if method == "Load" and loaded:
                return self._named(loaded[0])
            count = re.fullmatch(r"Load([2-4]?)", callee.member)
            return (f"uint{count[1]}", ()) if count is not None else None
        element = self._element(owner)
        if element is None:
            return None
        if callee.member in _ELEMENT_METHODS:
            return element
        shape = numeric_shape(element[0])
        if shape is not None and callee.member.startswith("Gather"):
            return numeric_type(shape[0], (4,)), ()
        if shape is not None and callee.member.startswith("SampleCmp"):
            return shape[0], ()
        return None
