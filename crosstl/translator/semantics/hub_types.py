"""Scalar and vector types of CrossGL expressions, inferred with lexical scopes.

Rule carrying needs operand types: whether ``a + b`` overflows like a signed 32-bit integer depends on the types of
``a`` and ``b``. This module infers them from declarations: globals, buffer-block members, constants, structure
members, parameters, block-scoped locals and loop variables. Inference is partial by design. It returns ``None``
when a type is not known, and the caller decides what an unknown type means for its rule.

Types are :class:`HubType` values (kind, bit width, lanes); aggregates (arrays, buffers, structures) are kept as the
AST's ``TypeNode`` objects and resolved on element and member access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .. import ast as A
from ..float_limit_constants import float_limit_constant
from ..ray_query_vocabulary import canonical_ray_query_type, ray_query_result_type
from ..standard_constants import standard_math_constant
from ..workgroup_operations import WORKGROUP_COLLECTIVES, WORKGROUP_VOTES
from .builtin_results import builtin_result, matrix_value, matrix_vector_product
from .constant_buffers import constant_buffer_element
from .rule_table import CONVERSION_SIGNATURES, CONVERT_SAT_GENERIC


@dataclass(frozen=True)
class HubType:
    """A scalar or vector value type: ``kind`` is ``i`` (signed), ``u`` (unsigned), ``f`` (float) or ``b`` (bool)."""

    kind: str
    bits: int
    lanes: int = 1

    @property
    def scalar(self) -> HubType:
        return HubType(self.kind, self.bits)

    def with_lanes(self, lanes: int) -> HubType:
        return HubType(self.kind, self.bits, lanes)


INT32 = HubType("i", 32)
UINT32 = HubType("u", 32)
FLOAT32 = HubType("f", 32)
BOOL = HubType("b", 1)

_SCALARS = {
    "int": INT32,
    "i32": INT32,
    "int32_t": INT32,
    "int32": INT32,
    "uint": UINT32,
    "u32": UINT32,
    "uint32_t": UINT32,
    "uint32": UINT32,
    "unsigned": UINT32,
    "float": FLOAT32,
    "f32": FLOAT32,
    "half": HubType("f", 16),
    "f16": HubType("f", 16),
    "float16": HubType("f", 16),
    "float16_t": HubType("f", 16),
    "min16float": HubType("f", 16),
    "double": HubType("f", 64),
    "f64": HubType("f", 64),
    "bool": BOOL,
    "char": HubType("i", 8),
    "i8": HubType("i", 8),
    "int8": HubType("i", 8),
    "int8_t": HubType("i", 8),
    "uchar": HubType("u", 8),
    "u8": HubType("u", 8),
    "uint8": HubType("u", 8),
    "uint8_t": HubType("u", 8),
    "short": HubType("i", 16),
    "i16": HubType("i", 16),
    "int16": HubType("i", 16),
    "int16_t": HubType("i", 16),
    "min16int": HubType("i", 16),
    "ushort": HubType("u", 16),
    "u16": HubType("u", 16),
    "uint16": HubType("u", 16),
    "uint16_t": HubType("u", 16),
    "min16uint": HubType("u", 16),
    "long": HubType("i", 64),
    "i64": HubType("i", 64),
    "int64": HubType("i", 64),
    "int64_t": HubType("i", 64),
    "ulong": HubType("u", 64),
    "u64": HubType("u", 64),
    "uint64": HubType("u", 64),
    "uint64_t": HubType("u", 64),
}
_GLSL_VECTOR = re.compile(r"([biud]?vec|[iu](?:8|16|64)vec|f16vec)([234])")
# Matrix constructors (``mat3``, ``dmat2x4``) are value constructors too, but
# ``type_from_name`` cannot represent them: a HubType has lanes, not rows and
# columns, so it returns ``None`` for matrices and ``is_pure_callee`` must
# recognise the spelling itself.
_GLSL_MATRIX = re.compile(r"(d|b|i|u|f16|f32|f64)?mat([234])(?:x([234]))?")
_MATRIX_ELEMENTS = {
    None: FLOAT32,
    "f32": FLOAT32,
    "f16": HubType("f", 16),
    "d": HubType("f", 64),
    "f64": HubType("f", 64),
    "i": INT32,
    "u": UINT32,
    "b": BOOL,
}
_GLSL_VECTOR_KIND = {
    "ivec": INT32,
    "uvec": UINT32,
    "vec": FLOAT32,
    "bvec": BOOL,
    "dvec": HubType("f", 64),
    "i8vec": HubType("i", 8),
    "u8vec": HubType("u", 8),
    "i16vec": HubType("i", 16),
    "u16vec": HubType("u", 16),
    "i64vec": HubType("i", 64),
    "u64vec": HubType("u", 64),
    "f16vec": HubType("f", 16),
}
_C_VECTOR = re.compile(r"([a-z0-9_]+?)([234])")
_SWIZZLE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}")
_BUFFER_WRAPPERS = frozenset(
    {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "RasterizerOrderedStructuredBuffer",
        "AppendStructuredBuffer",
        "ConsumeStructuredBuffer",
        "Buffer",
        "RWBuffer",
        "array",
        "device",
        "constant",
    }
)
# Built-in inputs the GLSL importer leaves undeclared.
_BUILTIN_VARIABLES = {
    "gl_GlobalInvocationID": UINT32.with_lanes(3),
    "gl_LocalInvocationID": UINT32.with_lanes(3),
    "gl_WorkGroupID": UINT32.with_lanes(3),
    "gl_WorkGroupSize": UINT32.with_lanes(3),
    "gl_NumWorkGroups": UINT32.with_lanes(3),
    "gl_LocalInvocationIndex": UINT32,
    "gl_SubgroupInvocationID": UINT32,
    "gl_SubgroupSize": UINT32,
    "gl_VertexIndex": INT32,
    "gl_InstanceIndex": INT32,
    "gl_VertexID": INT32,
    "gl_InstanceID": INT32,
    "gl_PrimitiveID": INT32,
    "gl_FragCoord": FLOAT32.with_lanes(4),
    "gl_Position": FLOAT32.with_lanes(4),
    "gl_PointCoord": FLOAT32.with_lanes(2),
    "gl_TessCoord": FLOAT32.with_lanes(3),
    # GLSL_EXT_ray_tracing.
    "gl_LaunchIDEXT": UINT32.with_lanes(3),
    "gl_LaunchSizeEXT": UINT32.with_lanes(3),
    "gl_WorldRayOriginEXT": FLOAT32.with_lanes(3),
    "gl_WorldRayDirectionEXT": FLOAT32.with_lanes(3),
    "gl_ObjectRayOriginEXT": FLOAT32.with_lanes(3),
    "gl_ObjectRayDirectionEXT": FLOAT32.with_lanes(3),
    "gl_HitTEXT": FLOAT32,
    "gl_RayTminEXT": FLOAT32,
    "gl_RayTmaxEXT": FLOAT32,
    "gl_HitKindEXT": UINT32,
    "gl_IncomingRayFlagsEXT": UINT32,
    "gl_InstanceCustomIndexEXT": INT32,
    "gl_GeometryIndexEXT": INT32,
}
# The ray tracing intrinsics of HLSL (DirectX Raytracing specification, "Shader intrinsics").
_RAY_VALUE_CALLS = {
    "DispatchRaysIndex": UINT32.with_lanes(3),
    "DispatchRaysDimensions": UINT32.with_lanes(3),
    "WorldRayOrigin": FLOAT32.with_lanes(3),
    "WorldRayDirection": FLOAT32.with_lanes(3),
    "ObjectRayOrigin": FLOAT32.with_lanes(3),
    "ObjectRayDirection": FLOAT32.with_lanes(3),
    "RayTMin": FLOAT32,
    "RayTCurrent": FLOAT32,
    "RayFlags": UINT32,
    "HitKind": UINT32,
    "InstanceIndex": UINT32,
    "InstanceID": UINT32,
    "PrimitiveIndex": UINT32,
    "GeometryIndex": UINT32,
}
_BOOL_RESULT_CALLS = frozenset({"any", "all", "isnan", "isinf", "isfinite"})
# The boolean calls whose result has the lanes of their operands.
_OPERAND_LANE_CALLS = frozenset({"isnan", "isinf", "isfinite", "and", "or"})
_FLOAT_RESULT_CALLS = frozenset({"length", "distance"})
SAME_AS_ARGUMENTS = frozenset(
    {
        "min",
        "max",
        "clamp",
        "abs",
        "fabs",
        "sign",
        "mix",
        "lerp",
        "select",
        "floor",
        "ceil",
        "trunc",
        "round",
        "fract",
        "sqrt",
        "rsqrt",
        "inversesqrt",
        "inverseSqrt",
        "exp",
        "exp2",
        "log",
        "log2",
        "pow",
        "sin",
        "cos",
        "tan",
        "atan",
        "atan2",
        "fmod",
        "mod",
        "saturate",
        "normalize",
        "fma",
        "mad",
        "reversebits",
        "bitfieldReverse",
        "roundEven",
        "asin",
        "acos",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp10",
        "log10",
        "degrees",
        "radians",
        "step",
        "smoothstep",
        "sinpi",
        "cospi",
        "fdim",
        "nextafter",
        "copysign",
    }
)
# Calls whose result has the first operand's type: ldexp(x, exponent), frexp(x, out exponent), modf(x, out whole),
# the vector functions, bit fields (after broadcasting the base, if needed), the derivatives
# and WGSL's read behind a barrier.
_SAME_AS_FIRST = frozenset(
    {"ldexp", "frexp", "modf", "cross", "reflect", "refract", "faceforward"}
    | {"bitfieldExtract", "bitfieldInsert", "uaddCarry", "usubBorrow"}
    | {"workgroupUniformLoad"}
    | {f"atomic{name}" for name in ("Load", "Add", "Sub", "Min", "Max", "And", "Or")}
    | {"atomicXor", "atomicExchange", "atomicCompSwap", "atomicCompareExchange"}
    | {
        f"{name}{detail}"
        for name in ("dFdx", "dFdy", "fwidth")
        for detail in ("", "Fine", "Coarse")
    }
    | {
        f"{name}{detail}"
        for name in ("ddx", "ddy")
        for detail in ("", "_fine", "_coarse")
    }
)
# The C library's functions (C17 7.12), POSIX scalb and Mojo's divmod elements keep the floating-point type.
# The importers write the conversions from integer operands first.
_C_FLOAT_FUNCTIONS = frozenset(
    "cbrt erf erfc expm1 fmax fmin hypot lgamma log1p logb nearbyint remainder rint "
    "scalb tgamma divmodQuotient divmodRemainder".split()
)
# GLSL's vector relations, which give a ``bool`` per component, and its bit counts, which give an ``int``.
VECTOR_RELATION_ARITIES = {
    "lessThan": 2,
    "lessThanEqual": 2,
    "greaterThan": 2,
    "greaterThanEqual": 2,
    "equal": 2,
    "notEqual": 2,
    "not": 1,
}
_BIT_COUNTS = frozenset({"bitCount", "findLSB", "findMSB"})
# Reads of a byte-address buffer; the plain ``buffer_load`` reads an element of whatever buffer it names.
_WORD_LOADS = {"buffer_load2": 2, "buffer_load3": 3, "buffer_load4": 4}
_WORD_LOAD_METHODS = {"Load": 1, "Load2": 2, "Load3": 3, "Load4": 4}
# ``buffer_load(b, address)`` and ``b.Load(address)`` of one of these read a word.
_BYTE_BUFFERS = frozenset(
    {
        "ByteAddressBuffer",
        "RWByteAddressBuffer",
        "RasterizerOrderedByteAddressBuffer",
    }
)
_PACKED_DOTS = {"dot4add_i8packed": INT32, "dot4add_u8packed": UINT32}
_CONVERSION_RESULTS = {
    name: {"int": INT32, "uint": UINT32}[result]
    for name, result in [
        *((n, signature[1]) for n, signature in CONVERSION_SIGNATURES.items()),
        *((n, generic[0]) for n, generic in CONVERT_SAT_GENERIC.items()),
    ]
}


def type_from_name(name) -> HubType | None:
    """The value type a type spelling denotes, or ``None`` for aggregates and unknown names."""
    name = str(name or "").replace(" ", "")
    if name in _SCALARS:
        return _SCALARS[name]
    match = _GLSL_VECTOR.fullmatch(name)
    if match:
        return _GLSL_VECTOR_KIND[match.group(1)].with_lanes(int(match.group(2)))
    match = re.fullmatch(r"vec([234])<(\w+)>", name)
    if match and match.group(2) in _SCALARS:
        return _SCALARS[match.group(2)].with_lanes(int(match.group(1)))
    match = _C_VECTOR.fullmatch(name)
    if match and match.group(1) in _SCALARS:
        return _SCALARS[match.group(1)].with_lanes(int(match.group(2)))
    return None


_NARROW_VECTOR = re.compile(r"([iu])(8|16)vec([234])")


def type_from_node(node) -> HubType | None:
    """The value type of a ``TypeNode`` (or spelling); ``None`` for aggregates, matrices and unknown types."""
    if node is None or isinstance(node, HubType):
        return node
    if isinstance(node, str):
        return type_from_name(node)
    if isinstance(node, A.PrimitiveType):
        return type_from_name(node.name)
    if isinstance(node, A.VectorType):
        element = type_from_node(node.element_type)
        size = node.size
        if element is None or not str(size).isdigit():
            return None
        return element.with_lanes(int(size))
    if isinstance(node, A.NamedType) and not node.generic_args:
        return type_from_name(node.name)
    if isinstance(node, A.ReferenceType):
        return type_from_node(node.referenced_type)
    return None


def buffer_value_type(node) -> HubType | None:
    """:func:`type_from_node`, which does not name GLSL's ``u8vec4`` and its kin."""
    match = _NARROW_VECTOR.fullmatch(str(getattr(node, "name", "") or ""))
    if match is None or getattr(node, "generic_args", None):
        return type_from_node(node)
    return HubType(match.group(1), int(match.group(2)), int(match.group(3)))


def element_type_node(node):
    """The element ``TypeNode`` of an array, buffer, pointer or reference type, or ``None``."""
    if isinstance(node, A.ArrayType):
        return node.element_type
    if isinstance(node, A.PointerType):
        return node.pointee_type
    if isinstance(node, A.ReferenceType):
        return element_type_node(node.referenced_type)
    if _is_pointer(node):
        return node.generic_args[0]
    if (
        isinstance(node, A.NamedType)
        and node.name in _BUFFER_WRAPPERS
        and node.generic_args
    ):
        return node.generic_args[0]
    return None


def _is_pointer(node) -> bool:
    if isinstance(node, A.ReferenceType):
        return _is_pointer(node.referenced_type)
    if isinstance(node, A.PointerType):
        return True
    # ``ptr<T>``, as CrossGL's own function parameters spell it.
    return (
        isinstance(node, A.NamedType)
        and node.name == "ptr"
        and len(node.generic_args or ()) == 1
        and isinstance(node.generic_args[0], A.TypeNode)
    )


def _struct_name(node):
    if isinstance(node, A.ReferenceType):
        return _struct_name(node.referenced_type)
    if isinstance(node, (A.NamedType, A.PrimitiveType)):
        return node.name
    return None


_TEXEL_READ_CALLS = frozenset(
    {
        "imageLoad",
        "subpassLoad",
        "texelFetch",
        "texelFetchOffset",
        "texture",
        "textureGather",
        "textureGatherOffset",
        "textureGrad",
        "textureGradOffset",
        "textureLod",
        "textureLodOffset",
        "textureOffset",
        "textureProj",
        "textureProjGrad",
        "textureProjLod",
        "textureProjOffset",
    }
)
# Calls that return a four-component texel even from a shadow (depth) texture: gathers, and texel fetches, which
# read the stored value instead of comparing it.
_SHADOW_GATHER_CALLS = frozenset(
    {"textureGather", "textureGatherOffset", "texelFetch", "texelFetchOffset"}
)
_TEXEL_RESOURCE = re.compile(
    r"([iu]64(?=image)|[iu]?)(image|sampler|texture|subpassInput)\w*?(Shadow)?"
)
_SIZE_QUERIES = frozenset({"textureSize", "imageSize"})
_RESOURCE_QUERIES = _SIZE_QUERIES | {
    "textureQueryLevels",
    "textureSamples",
    "imageSamples",
}
RESOURCE_VALUE_CALLS = _TEXEL_READ_CALLS | _RESOURCE_QUERIES
_RESOURCE_SHAPE = re.compile(
    r"(?:[iu]64(?=image)|[iu]?)(?:image|sampler|texture)(1D|2DRect|2D|3D|Cube|Buffer)(?:MS)?(Array)?"
)
_SIZE_LANES = {"1D": 1, "Buffer": 1, "2D": 2, "2DRect": 2, "Cube": 2, "3D": 3}
_TEXEL_KINDS = {
    "": FLOAT32,
    "i": INT32,
    "u": UINT32,
    "i64": HubType("i", 64),
    "u64": HubType("u", 64),
}


def _constant_block_value(declared):
    """The type of the value a ``ConstantBuffer<T>`` holds; any other type as it is."""
    held = constant_buffer_element(declared)
    return declared if held is None else held


# Subgroup operations whose result has the type of their first operand.
_WAVE_OPERATIONS_OF_THEIR_VALUE = frozenset(
    "WaveReadLaneAt WaveReadLaneFirst WaveShuffleDown WaveShuffleUp WaveShuffleXor WaveShuffleAndFillUp WaveRotate "
    "WaveClusteredRotate QuadReadLaneAt QuadReadAcrossX QuadReadAcrossY QuadReadAcrossDiagonal".split()
) | {
    f"{lanes}{operation}"
    for lanes in (
        "WaveActive WavePrefix WavePrefixInclusive WavePrefixExclusive WaveClustered WaveMulti WaveMultiPrefix "
        "WaveMultiPrefixInclusive WaveMultiPrefixExclusive QuadActive"
    ).split()
    for operation in "Sum Product Min Max BitAnd BitOr BitXor".split()
}

# CUDA's warp functions that give another lane's value, their second argument.
_WARP_MOVES = frozenset(
    {"__shfl_sync", "__shfl_up_sync", "__shfl_down_sync", "__shfl_xor_sync"}
)
_WAVE_RESULTS = {
    "WaveActiveBallot": HubType("u", 32, 4),
    "WaveActiveCountBits": HubType("u", 32, 1),
    "WavePrefixCountBits": HubType("u", 32, 1),
}


# The program's annotation that its source computes 8- and 16-bit scalars in their own type.
KEEPS_NARROW_TYPES = "cgl_keeps_narrow_types"
_SEPARATE_SAMPLER_TYPES = frozenset(
    {
        "sampler",
        "samplerShadow",
        "comparison_sampler",
        "SamplerState",
        "SamplerComparisonState",
    }
)


class TypeScope:
    """Lexical scopes of declared names, plus the program's structures, constants and functions.

    CrossGL computes two ``uint16_t`` in ``int``, as C++ does. In a program that was read from HLSL, GLSL, SPIR-V or
    Slang the result is a ``uint16_t``, see :data:`KEEPS_NARROW_TYPES`.
    """

    def __init__(self, program):
        annotations = getattr(program, "annotations", None) or {}
        self.keeps_narrow = bool(annotations.get(KEEPS_NARROW_TYPES))
        self.structs: dict[str, dict[str, object]] = {}
        self.functions: dict[str, object] = {}
        self.constants: dict[str, object] = {}
        self._fallback: dict[str, object] = {}
        self._frames: list[dict[str, object]] = [{}]
        for struct in iter_structs(program):
            members = {}
            for member in getattr(struct, "members", None) or []:
                member_type = getattr(member, "member_type", None)
                if member_type is None:
                    member_type = getattr(member, "var_type", None)
                if getattr(member, "name", None):
                    members[member.name] = member_type
            self.structs[struct.name] = members
        overloaded = set()
        self.generics: dict[str, list] = {}
        for function in iter_functions(program):
            if getattr(function, "generic_params", None):
                self.generics.setdefault(function.name, []).append(function)
            known = self.functions.get(function.name)
            if known is not None and _type_key(known) != _type_key(
                function.return_type
            ):
                overloaded.add(function.name)
            self.functions[function.name] = function.return_type
        for name in overloaded:
            self.functions[name] = None
        # The functions of each name whose overloads return different types.
        self.overloads = {name: [] for name in overloaded}
        for function in iter_functions(program) if overloaded else ():
            if function.name in overloaded:
                self.overloads[function.name].append(function)

    # Scopes ---------------------------------------------------------------------------------------------------
    def push(self):
        self._frames.append({})

    def pop(self):
        self._frames.pop()

    def declare(self, name, type_node):
        if name:
            self._frames[-1][name] = type_node

    def declare_block_members(self, variable):
        """Members of an unnamed interface block are visible as names; they rank below every declaration."""
        struct = self.structs.get(_struct_name(getattr(variable, "var_type", None)))
        if struct is None:
            return
        for name, member_type in struct.items():
            self._fallback.setdefault(name, member_type)

    def declare_cbuffer(self, cbuffer):
        for member in getattr(cbuffer, "members", None) or []:
            member_type = getattr(member, "member_type", None) or getattr(
                member, "var_type", None
            )
            self.declare(getattr(member, "name", None), member_type)

    def lookup(self, name):
        for frame in reversed(self._frames):
            if name in frame:
                return frame[name]
        return self._fallback.get(name)

    def is_declared(self, name) -> bool:
        return any(name in frame for frame in self._frames) or name in self._fallback

    def is_separate_sampler(self, expr) -> bool:
        """Whether ``expr`` is a sampler by itself, as the second argument of a texture call is in most languages."""
        if isinstance(expr, A.FunctionCallNode):
            return call_name(expr) == "sampler"
        kind = self.node_type(expr)
        while (element := element_type_node(kind)) is not None:
            kind = element
        name = kind if isinstance(kind, str) else getattr(kind, "name", None)
        return name in _SEPARATE_SAMPLER_TYPES

    # Inference ------------------------------------------------------------------------------------------------
    def node_type(self, expr):
        """The ``TypeNode`` of a named, indexed or member expression (aggregates included), or ``None``."""
        if isinstance(expr, A.IdentifierNode):
            return _constant_block_value(self.lookup(expr.name))
        if isinstance(expr, A.ArrayAccessNode):
            base = self.node_type(expr.array_expr)
            if base is None:
                return None
            return _constant_block_value(element_type_node(base))
        if isinstance(expr, (A.MemberAccessNode, A.PointerAccessNode)):
            members = self.structs.get(_struct_name(self._object_type(expr)))
            if members is not None:
                return members.get(expr.member)
        if isinstance(expr, A.UnaryOpNode) and expr.op == "*":
            pointer = self.node_type(expr.operand)
            return element_type_node(pointer) if pointer is not None else None
        if isinstance(expr, (A.PointerReinterpretNode, A.CastNode)):
            return expr.target_type
        if self._loads_an_element(expr):
            return element_type_node(self.node_type(expr.arguments[0]))
        if isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            if name == "transpose" and name not in self.functions and expr.arguments:
                return _transposed(self.node_type(expr.arguments[0]))
            returned = self.functions.get(name)
            return (
                returned if isinstance(returned, (A.ArrayType, A.MatrixType)) else None
            )
        if isinstance(expr, A.BinaryOpNode) and expr.op in ("+", "-"):
            # ``p + n`` and ``n + p`` point into the memory of ``p``, a pointer or a buffer or array that decays to
            # one. The difference of two pointers is a number.
            left, right = self.node_type(expr.left), self.node_type(expr.right)
            points = [element_type_node(node) is not None for node in (left, right)]
            if points[0] != points[1]:
                return left if points[0] else right
        return None

    def member_types(self, node):
        """The member types of the structure that the type ``node`` names, in order, or ``None``."""
        members = self.structs.get(_struct_name(node))
        return None if members is None else list(members.values())

    def struct_name(self, access):
        """The name of the structure whose member ``access`` reads, or ``None``."""
        return _struct_name(self._object_type(access))

    def _loads_an_element(self, expr) -> bool:
        """Whether ``expr`` is CrossGL's read of a buffer element, ``buffer_load(buffer, index)``."""
        return (
            isinstance(expr, A.FunctionCallNode)
            and call_name(expr) == "buffer_load"
            and "buffer_load" not in self.functions
            and bool(expr.arguments)
        )

    def _object_type(self, access):
        """The type a member access reads from: the pointee for ``p->member`` and for ``p.member`` of a pointer,
        and ``T`` for a member of a ``ConstantBuffer<T>``."""
        if isinstance(access, A.PointerAccessNode):
            return element_type_node(self.node_type(access.pointer_expr))
        declared = self.node_type(access.object_expr)
        if declared is None and isinstance(access.object_expr, A.FunctionCallNode):
            name = call_name(access.object_expr)
            if name in self.functions:
                declared = self.functions[name]
            elif name in self.structs:
                return A.NamedType(name)  # a structure built in place
        if _is_pointer(declared):
            return element_type_node(declared)
        return constant_buffer_element(declared) or declared

    def infer(self, expr) -> HubType | None:
        """The value type of an expression, or ``None`` when it cannot be inferred."""
        if isinstance(expr, A.LiteralNode):
            return _literal_type(expr)
        if isinstance(expr, A.IdentifierNode):
            declared = self.node_type(expr)
            if declared is not None:
                return type_from_node(declared)
            if not self.is_declared(expr.name):
                if float_limit_constant(expr.name) is not None:
                    # INFINITY, NAN, FLT_MAX, ...: binary32 constants of the source environments.
                    return FLOAT32
                constant = standard_math_constant(expr.name)
                if constant is not None:
                    return (
                        FLOAT32 if constant.scalar_type == "float" else HubType("f", 64)
                    )
                return _BUILTIN_VARIABLES.get(expr.name)
            return None
        if isinstance(expr, A.BinaryOpNode):
            return self._infer_binary(expr)
        if isinstance(expr, A.UnaryOpNode):
            if expr.op == "!":
                operand = self.infer(expr.operand)
                return BOOL.with_lanes(operand.lanes) if operand else BOOL
            if expr.op == "*":
                return type_from_node(self.node_type(expr))
            if expr.op == "&":
                return None  # an address, not a value of the operand's type
            operand = self.infer(expr.operand)
            if expr.op in ("-", "~", "+") and operand and not self.keeps_narrow:
                return promote(operand)
            return operand
        if isinstance(expr, A.TernaryOpNode):
            return self._infer_selection(
                expr.condition, expr.true_expr, expr.false_expr
            )
        if isinstance(expr, A.ArrayAccessNode):
            return self._infer_index(expr)
        if isinstance(expr, A.MemberAccessNode):
            return self._infer_member(expr.object_expr, expr.member, expr)
        if isinstance(expr, A.PointerAccessNode):
            return type_from_node(self.node_type(expr))
        if isinstance(expr, A.SwizzleNode):
            return self._infer_member(expr.vector_expr, expr.components, None)
        if isinstance(expr, A.CastNode):
            return type_from_node(expr.target_type)
        if isinstance(expr, A.ConstructorNode):
            return type_from_node(expr.constructor_type)
        if isinstance(expr, A.RayQueryOpNode):
            return type_from_name(ray_query_result_type(expr.operation) or "")
        if isinstance(expr, A.FunctionCallNode):
            if isinstance(expr.function, A.MemberAccessNode):
                return self._infer_method(expr.function)
            return self._infer_call(expr)
        if isinstance(expr, A.WaveOpNode):
            arguments = expr.arguments or []
            if expr.operation in _WAVE_OPERATIONS_OF_THEIR_VALUE and arguments:
                return self.infer(arguments[0])
            return _WAVE_RESULTS.get(expr.operation)
        if isinstance(expr, A.AssignmentNode):
            return self.infer(expr.target)
        return None

    def infer_certain(self, expr) -> HubType | None:
        """:meth:`infer`, or ``None`` where it takes the lanes of a boolean result from an operand it cannot type."""
        value = self.infer(expr)
        if value is None or value.kind != "b" or self._lanes_are_known(expr):
            return value
        return None

    def _lanes_are_known(self, expr) -> bool:
        if isinstance(expr, A.BinaryOpNode):
            operands = [expr.left, expr.right]
        elif isinstance(expr, A.UnaryOpNode):
            operands = [expr.operand]
        elif isinstance(expr, A.TernaryOpNode):
            operands = [expr.true_expr, expr.false_expr]
        elif isinstance(expr, A.FunctionCallNode):
            name = call_name(expr)
            if name in self.functions or name not in _OPERAND_LANE_CALLS:
                return True
            operands = expr.arguments or []
        else:
            return True
        return all(self.infer_certain(operand) is not None for operand in operands)

    def _infer_selection(self, condition, first, second):
        """The values' common type; a vector condition selects by component and repeats scalar values.

        Values of one type keep it: C++ does not promote two ``uchar`` values of ``?:`` to ``int``.
        """
        value, other, mask = self.infer(first), self.infer(second), None
        if value != other:
            kept = _narrow_result("?:", value, other) if self.keeps_narrow else None
            value = kept or _common_type(value, other)
        if value is not None and value.lanes == 1:
            mask = self.infer(condition)
        return value.with_lanes(mask.lanes) if mask is not None else value

    def _infer_binary(self, expr):
        op = expr.op
        left, right = self.infer(expr.left), self.infer(expr.right)
        if op in ("&&", "||", "^^"):
            # Vector operands combine component by component.
            return BOOL.with_lanes(
                max(left.lanes if left else 1, right.lanes if right else 1)
            )
        if op in ("<", "<=", ">", ">=", "==", "!="):
            lanes = max(left.lanes if left else 1, right.lanes if right else 1)
            return BOOL.with_lanes(lanes)
        if op == "*" and (left is None) != (right is None):
            return matrix_vector_product(self, expr.left, expr.right, (left, right))
        kept = _narrow_result(op, left, right) if self.keeps_narrow else None
        return kept or component_result(op, left, right)

    def _infer_index(self, expr):
        base = self.node_type(expr.array_expr)
        if base is not None:
            element = element_type_node(base)
            if element is not None:
                return type_from_node(element)
            matrix = _matrix_column(base)
            if matrix is not None:
                return matrix
        value = self.infer(expr.array_expr)
        if value is None:
            matrix = matrix_value(self, expr.array_expr)
            return None if matrix is None else matrix[0]
        return value.scalar if value.lanes > 1 else None

    def _infer_member(self, object_expr, member, member_expr):
        if member_expr is not None:
            declared = self.node_type(member_expr)
            if declared is not None:
                return type_from_node(declared)
        value = self.infer(object_expr)
        if value is not None and value.lanes > 1 and _SWIZZLE.fullmatch(member or ""):
            return value.with_lanes(len(member)) if len(member) > 1 else value.scalar
        return None

    def _infer_method(self, access):
        """The type of a call of ``access``, when it is a method of a ray query or a load of a byte-address buffer."""
        declared = self.node_type(access.object_expr)
        if _struct_name(declared) in _BYTE_BUFFERS:
            words = _WORD_LOAD_METHODS.get(access.member)
            return UINT32.with_lanes(words) if words else None
        if canonical_ray_query_type(str(getattr(declared, "name", ""))) is None:
            return None
        return type_from_name(ray_query_result_type(access.member) or "")

    def _infer_call(self, expr):
        carried = expr.annotations.get("cgl_rule_type")
        if carried is not None:
            return carried
        name = call_name(expr)
        arguments = expr.arguments or []
        reinterpreted = _reinterpreted_type(name, expr)
        if reinterpreted is not None:
            return reinterpreted
        converted = _CONVERSION_RESULTS.get(name)
        if converted is not None:
            # A rule conversion's result has its own scalar type and the operand's lanes.
            first = self.infer(arguments[0]) if arguments else None
            return converted.with_lanes(first.lanes) if first is not None else None
        if name.startswith("__cgl_") and name not in self.functions:
            result = self.infer(arguments[0]) if arguments else None
            for argument in arguments[1:]:
                result = arithmetic_result(result, self.infer(argument))
            return result
        direct = type_from_name(name)
        if direct is not None:
            return direct
        if not arguments and name in _RAY_VALUE_CALLS and name not in self.functions:
            return _RAY_VALUE_CALLS[name]
        if name in WORKGROUP_COLLECTIVES and name not in self.functions:
            # A workgroup vote is a bool; every other collective has its first operand's type.
            if name in WORKGROUP_VOTES:
                return BOOL
            return self.infer(arguments[0]) if arguments else None
        if name in ("and", "or") and name not in self.functions:
            lanes = [value.lanes for value in map(self.infer, arguments) if value]
            return BOOL.with_lanes(max(lanes, default=1))
        if name == "select" and len(arguments) == 3 and name not in self.functions:
            return self._infer_selection(arguments[2], *arguments[:2])
        first = self.infer(arguments[0]) if arguments else None
        lanes = first.lanes if first is not None else 1
        if name in ("asuint", "floatBitsToUint"):
            return UINT32.with_lanes(lanes)
        if name in ("asint", "floatBitsToInt"):
            return INT32.with_lanes(lanes)
        if name in ("asfloat", "intBitsToFloat", "uintBitsToFloat"):
            return FLOAT32.with_lanes(lanes)
        if name in ("asuint16", "asint16", "asfloat16"):
            return HubType(name[2], 16, lanes)
        if name == "doubleBitsToLong":
            return HubType("i", 64, lanes)
        if name == "longBitsToDouble":
            return HubType("f", 64, lanes)
        if name in ("unpackDouble2x32", "packDouble2x32"):
            return UINT32.with_lanes(2) if name[0] == "u" else HubType("f", 64)
        if name in _BOOL_RESULT_CALLS:
            return BOOL.with_lanes(lanes) if name.startswith("is") else BOOL
        if name in _FLOAT_RESULT_CALLS:
            return first.scalar if first is not None else None
        if name == "dot":
            narrow = first is not None and first.kind in "iu" and first.bits < 32
            if narrow and not self.keeps_narrow:
                return HubType(first.kind, 32)
            return first.scalar if first is not None else None
        if name in _SAME_AS_FIRST and name not in self.functions:
            if name == "bitfieldInsert" and len(arguments) == 4:
                return bitfield_broadcast_type(first, self.infer(arguments[1])) or first
            return first
        if name in VECTOR_RELATION_ARITIES and name not in self.functions:
            # A scalar on the left broadcasts across the right-hand vector.
            # Leave an unknown width to the target instead of discarding a reduction.
            if first is not None and lanes == 1 and len(arguments) == 2:
                second = self.infer(arguments[1])
                return BOOL.with_lanes(second.lanes) if second is not None else None
            return BOOL.with_lanes(lanes) if first is not None else None
        if name in _BIT_COUNTS and name not in self.functions:
            return INT32.with_lanes(lanes) if first is not None else None
        if name in _PACKED_DOTS and name not in self.functions:
            return _PACKED_DOTS[name]
        if name == "ilogb" and name not in self.functions:
            return INT32.with_lanes(lanes)
        if name in SAME_AS_ARGUMENTS and arguments:
            result = first
            for value in map(self.infer, arguments[1:]):
                if value is not None and value == result and value.kind in "iu":
                    continue  # These functions exist for every integer type.
                kept = (
                    _narrow_result(name, result, value) if self.keeps_narrow else None
                )
                result = kept or arithmetic_result(result, value)
            return result
        if name in _WARP_MOVES and name not in self.functions and len(arguments) > 1:
            return self.infer(arguments[1])
        if name in _C_FLOAT_FUNCTIONS and name not in self.functions and arguments:
            result = first
            for argument in arguments[1:]:
                result = arithmetic_result(result, self.infer(argument))
            return result if result is not None and result.kind == "f" else None
        if name.startswith("textureCompare") and name not in self.functions:
            # A depth comparison returns how much of the footprint passed.
            return FLOAT32
        if name == "textureSamplePosition" and name not in self.functions:
            # A multisample texture's sample position relative to the pixel centre (:mod:`.texture_operands`).
            return FLOAT32.with_lanes(2)
        if name.startswith("textureCompare") and name not in self.functions:
            # CrossGL's depth comparisons (:mod:`.shadow_samples`) each return one filtered result.
            return FLOAT32
        texel = self._infer_texel_call(name, arguments)
        if texel is None:
            texel = self._infer_resource_query(name, arguments)
        if texel is not None:
            return texel
        if self._loads_an_element(expr):
            element = self.node_type(expr)
            if element is None:
                kind = _struct_name(self.node_type(expr.arguments[0]))
                return UINT32 if kind in _BYTE_BUFFERS else None
            return type_from_node(element)
        if name in _WORD_LOADS and name not in self.functions:
            return UINT32.with_lanes(_WORD_LOADS[name])
        generics = self.generics and self.generics.get(name.partition("<")[0].strip())
        if generics:
            from .generic_results import generic_result

            result = generic_result(self, generics, name, expr)
            if result is not None:
                return result
        if name in self.overloads:
            return self._infer_overload(name, expr)
        if name in self.functions:
            return type_from_node(self.functions[name])
        return builtin_result(name, self, arguments)

    def _infer_resource_query(self, name, arguments):
        """The ``int`` or ``ivec`` of a size, level or sample count (GLSL 4.60 sections 8.9.1 and 8.12)."""
        if name not in _RESOURCE_QUERIES or not arguments or name in self.functions:
            return None
        resource = self.node_type(arguments[0])
        shape = _RESOURCE_SHAPE.match(str(getattr(resource, "name", "") or ""))
        if shape is None:
            return None
        if name not in _SIZE_QUERIES:
            return INT32
        return INT32.with_lanes(_SIZE_LANES[shape[1]] + (shape[2] is not None))

    def _infer_overload(self, name, expr):
        """The type that the overloads fitting the arguments of ``expr`` best return, if it is one type."""
        from .overloaded_functions import fitting_overloads

        results = {
            type_from_node(function.return_type)
            for function in fitting_overloads(self.overloads[name], expr, self)
        }
        return results.pop() if len(results) == 1 else None

    def _infer_texel_call(self, name, arguments):
        """The four-component texel a texture or storage-image read returns.

        GLSL 4.60 sections 8.9 and 8.12: reads return a ``gvec4`` of the
        resource's component type; a depth comparison returns a ``float``, a texel fetch from a depth texture its
        stored texel. Only a combined ``sampler*Shadow`` compares: a separate ``texture*Shadow`` read through a
        sampler argument returns the stored depth as a texel, and CrossGL spells its comparisons ``textureCompare``.
        """
        if name not in _TEXEL_READ_CALLS or not arguments:
            return None
        resource = self.node_type(arguments[0])
        if resource is None and isinstance(arguments[0], A.FunctionCallNode):
            resource = self.functions.get(call_name(arguments[0]))
        match = _TEXEL_RESOURCE.fullmatch(str(getattr(resource, "name", "") or ""))
        if match is None:
            return None
        if (
            match.group(3)
            and match.group(2) != "texture"
            and name not in _SHADOW_GATHER_CALLS
        ):
            return FLOAT32
        return _TEXEL_KINDS[match.group(1)].with_lanes(4)


# The ``x++``/``--x`` helpers (``step_values.STEP_HELPER_PREFIX``) write their operand,
# and so do the definitions of the built-in functions with an ``out`` parameter (:mod:`.builtin_definitions`).
_WRITING_RULE_PREFIXES = ("cgl_rule_wrap_", "cgl_rule_builtin_out_")


def is_pure_callee(name: str) -> bool:
    """Value constructors, bit casts, rule intrinsics and math built-ins that neither write nor read memory."""
    if name.startswith(_WRITING_RULE_PREFIXES):
        return False
    return (
        type_from_name(name) is not None
        or _GLSL_MATRIX.fullmatch(str(name or "")) is not None
        or name.startswith(("__cgl_", "cgl_rule_"))
        or name in ("asint", "asuint", "asfloat", "floatBitsToInt", "floatBitsToUint")
        or name in ("intBitsToFloat", "uintBitsToFloat", "dot", "length", "distance")
        or name in SAME_AS_ARGUMENTS
        or name in ("ldexp", "ilogb", "doubleBitsToLong", "longBitsToDouble")
        or name in ("asuint16", "asint16", "asfloat16")
        or name in ("packDouble2x32", "unpackDouble2x32")
        or name in ("NonUniformResourceIndex", "nonuniformEXT")
        or name in ("transpose", "determinant", "inverse", "outerProduct")
        or name in ("matrixCompMult", "as_type", "bitcast")
        or _REINTERPRETATION.fullmatch(name) is not None
    )


_REINTERPRETATION = re.compile(r"(?:as_type|bitcast)<(.+)>")


def _reinterpreted_type(name, expr):
    """The type ``as_type<T>(x)`` or ``bitcast<T>(x)`` gives, however the call was parsed."""
    generic = getattr(expr, "generic_args", None) or []
    if name in ("as_type", "bitcast"):
        return type_from_node(generic[0]) if len(generic) == 1 else None
    match = None if generic else _REINTERPRETATION.fullmatch(name)
    return type_from_name(match.group(1)) if match else None


def call_name(expr) -> str:
    function = getattr(expr, "function", None)
    if isinstance(function, A.IdentifierNode):
        return function.name
    if isinstance(function, str):
        return function
    return ""


def promote(value: HubType) -> HubType:
    """Integer promotion: booleans and integers narrower than 32 bits compute as ``int``.

    A vector of narrow integers keeps its width in every source language (MSL 2.2.3, OpenCL C 6.3, the explicit
    arithmetic types of GLSL and HLSL).
    """
    if value.kind == "b" or (
        value.kind in ("i", "u") and value.bits < 32 and value.lanes == 1
    ):
        return INT32.with_lanes(value.lanes)
    return value


def _narrow_result(op, left: HubType | None, right: HubType | None) -> HubType | None:
    """The 8- or 16-bit type of an operation in a source without promotion, ``None`` when an operand is wider."""

    def is_narrow(value):
        return value is not None and value.kind in ("i", "u") and value.bits < 32

    if not is_narrow(left):
        return None
    lanes = max(left.lanes, right.lanes if right is not None else 1)
    if op in ("<<", ">>"):
        return left.with_lanes(lanes)
    if not is_narrow(right):
        return None
    if left.bits == right.bits:
        return HubType("u" if "u" in (left.kind, right.kind) else "i", left.bits, lanes)
    return max(left, right, key=lambda value: value.bits).with_lanes(lanes)


def component_result(
    op: str, left: HubType | None, right: HubType | None
) -> HubType | None:
    """The type of a component-wise arithmetic, bitwise or shift operation."""
    if op in ("<<", ">>"):
        if left is None:
            return None
        promoted = promote(left)
        if right is not None and right.lanes > promoted.lanes:
            return promoted.with_lanes(right.lanes)
        return promoted
    if op in ("&", "|", "^"):
        return _common_type(left, right)
    if op in ("+", "-", "*", "/", "%"):
        return arithmetic_result(left, right)
    return None


def bitfield_broadcast_type(base, insert):
    """Common integer vector for a single scalar bitfieldInsert operand."""
    if not base or not insert or base.lanes == insert.lanes:
        return None
    if min(base.lanes, insert.lanes) != 1:
        return None
    if base.kind not in {"i", "u"} or insert.kind not in {"i", "u"}:
        return None
    if base.scalar == insert.scalar:
        return insert if base.lanes == 1 else base
    if base.bits == insert.bits == 32:
        # Use the same promotion as the component-wise library helpers,
        # including for an unsuffixed zero beside an unsigned vector.
        return arithmetic_result(base, insert)
    return None


def arithmetic_result(left: HubType | None, right: HubType | None) -> HubType | None:
    """The usual arithmetic conversions of two operand types; ``None`` when either is unknown."""
    if left is None or right is None:
        return None
    lanes = max(left.lanes, right.lanes)
    if "f" in (left.kind, right.kind):
        bits = max(
            left.bits if left.kind == "f" else 0, right.bits if right.kind == "f" else 0
        )
        return HubType("f", bits, lanes)
    left, right = promote(left.with_lanes(lanes)), promote(right.with_lanes(lanes))
    if left.kind == right.kind:
        return HubType(left.kind, max(left.bits, right.bits), lanes)
    unsigned, signed = (left, right) if left.kind == "u" else (right, left)
    if unsigned.bits >= signed.bits:
        return HubType("u", unsigned.bits, lanes)
    return HubType("i", signed.bits, lanes)


def _common_type(left: HubType | None, right: HubType | None) -> HubType | None:
    """The type of ``?:``, ``&``, ``|`` and ``^``: ``bool`` for two ``bool`` operands, else as for arithmetic.

    C++ promotes the operands of the bitwise operators to ``int``, but every target writes the ``bool`` operator.
    """
    if left is not None and right is not None and left.kind == right.kind == "b":
        return BOOL.with_lanes(max(left.lanes, right.lanes))
    return arithmetic_result(left, right)


def _literal_type(literal):
    declared = type_from_node(literal.literal_type)
    if declared is not None:
        return declared
    value = literal.value
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT32
    if isinstance(value, float):
        return FLOAT32
    text = str(value)
    if re.fullmatch(r"-?\d+[uU]", text):
        return UINT32
    if re.fullmatch(r"-?\d+", text):
        return INT32
    return None


def _matrix_column(node):
    if isinstance(node, A.MatrixType):
        element = type_from_node(node.element_type)
        return element.with_lanes(int(node.rows)) if element is not None else None
    # The parser keeps ``f16mat3`` and ``f16mat2x3`` as names.
    named = _GLSL_MATRIX.fullmatch(str(getattr(node, "name", None) or ""))
    if named is None:
        return None
    prefix, columns, rows = named.groups()
    return _MATRIX_ELEMENTS[prefix].with_lanes(int(rows or columns))


def _matrix_columns(node):
    """The number of columns of the matrix type ``node``."""
    if isinstance(node, A.MatrixType):
        return int(node.cols)
    return int(_GLSL_MATRIX.fullmatch(str(node.name)).group(2))


def _transposed(node):
    if isinstance(node, A.MatrixType):
        return A.MatrixType(node.element_type, node.cols, node.rows)
    named = _GLSL_MATRIX.fullmatch(str(getattr(node, "name", None) or ""))
    if named is None:
        return None
    prefix, columns, rows = named.groups()
    return A.NamedType(f"{prefix or ''}mat{rows or columns}x{columns}")


def _type_key(node):
    return repr(node)


def iter_structs(program):
    yield from getattr(program, "structs", None) or []
    yield from getattr(program, "cbuffers", None) or []
    for stage in _stages(program):
        yield from getattr(stage, "local_structs", None) or []
        yield from getattr(stage, "local_cbuffers", None) or []


def iter_functions(program):
    yield from getattr(program, "functions", None) or []
    for stage in _stages(program):
        yield from getattr(stage, "local_functions", None) or []
        if getattr(stage, "entry_point", None) is not None:
            yield stage.entry_point


def resource_declarations(program):
    """The global variables of ``program``, those of its stages, and the parameters of its functions."""
    yield from getattr(program, "global_variables", None) or []
    for stage in _stages(program):
        yield from getattr(stage, "local_variables", None) or []
    for function in iter_functions(program):
        yield from function.parameters or []


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)
