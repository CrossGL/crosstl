"""OpenGL combined texture image unit binding limits for GLSL output.

OpenGL assigns each combined sampler uniform one texture image unit, and a fixed-size sampler array
``layout(binding = B) uniform sampler2D textures[N]`` consecutive units ``B`` through ``B + N - 1``
(GLSL 4.60 section 4.4.6, GLSL ES 3.10/3.20 section 4.4.5). Every bound unit must stay below
``gl_MaxCombinedTextureImageUnits`` (80 in desktop GLSL and glslang's default resource limits; 48 in
GLSL ES 3.10, section 7.3). Vulkan-only GLSL programs (ray tracing, mesh/task stages, buffer references,
or ``perprimitiveEXT`` interface qualifiers) bind a sampler array as one descriptor and are checked
under Vulkan rules, so the OpenGL unit ceiling does not apply to them.
"""

from __future__ import annotations

import ast as py_ast
import math
import re
from typing import Any

from .. import ast as crossgl_ast
from ..refusals import OpenGLRefusal
from ..semantics.argument_buffer_data import _type_names
from ..semantics.hub_types import iter_structs
from ..semantics.mesh_primitive_inputs import reads_primitive_inputs
from ..stage_utils import normalize_stage_name

__all__ = [
    "OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS",
    "OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS",
    "collect_glsl_constant_values",
    "evaluate_glsl_constant_int",
    "opengl_combined_texture_image_units_limit",
    "validate_opengl_sampler_bindings",
]

OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS = 80
OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS = 48

_GLSL_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_VULKAN_ONLY_EXTENSION = re.compile(
    r"^[ \t]*#[ \t]*extension[ \t]+"
    r"GL_EXT_(?:ray_query|ray_tracing|mesh_shader|buffer_reference2?)"
    r"[ \t]*:[ \t]*(?:require|enable)\b",
    re.MULTILINE,
)
_PER_PRIMITIVE_QUALIFIERS = frozenset({"perprimitive", "perprimitiveext"})

_SIGNED_INT32_TYPES = frozenset(
    {
        "i8",
        "i16",
        "i32",
        "char",
        "short",
        "int",
        "int8_t",
        "int16_t",
        "int32_t",
        "signed",
        "signedchar",
        "signedshort",
        "signedint",
    }
)
_SIGNED_INT64_TYPES = frozenset(
    {
        "i64",
        "long",
        "int64_t",
        "signedlong",
        "signedlonglong",
    }
)
_SIGNED_INT_TYPES = _SIGNED_INT32_TYPES | _SIGNED_INT64_TYPES
_UNSIGNED_INT32_TYPES = frozenset(
    {
        "u8",
        "u16",
        "u32",
        "uchar",
        "ushort",
        "uint",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "unsigned",
        "unsignedchar",
        "unsignedshort",
        "unsignedint",
    }
)
_UNSIGNED_INT64_TYPES = frozenset(
    {
        "u64",
        "ulong",
        "size_t",
        "uint64_t",
        "unsignedlong",
        "unsignedlonglong",
    }
)
_UNSIGNED_INT_TYPES = _UNSIGNED_INT32_TYPES | _UNSIGNED_INT64_TYPES


class _Int32(int):
    """32-bit signed GLSL integer with two's-complement wrap semantics."""


class _Uint32(int):
    """32-bit unsigned GLSL integer with modulo-2^32 wrap semantics."""


class _Int64(int):
    """64-bit signed GLSL integer with two's-complement wrap semantics."""


class _Uint64(int):
    """64-bit unsigned GLSL integer with modulo-2^64 wrap semantics."""


_TYPED_INT_CLASSES = (_Int32, _Uint32, _Int64, _Uint64)


def _wrap_i32(value: int) -> _Int32:
    wrapped = int(value) & 0xFFFFFFFF
    return _Int32(wrapped - 0x100000000 if wrapped >= 0x80000000 else wrapped)


def _wrap_u32(value: int) -> _Uint32:
    return _Uint32(int(value) & 0xFFFFFFFF)


def _wrap_i64(value: int) -> _Int64:
    wrapped = int(value) & 0xFFFFFFFFFFFFFFFF
    return _Int64(
        wrapped - 0x10000000000000000 if wrapped >= 0x8000000000000000 else wrapped
    )


def _wrap_u64(value: int) -> _Uint64:
    return _Uint64(int(value) & 0xFFFFFFFFFFFFFFFF)


def _int_bits(value: int) -> int:
    return 64 if isinstance(value, (_Int64, _Uint64)) else 32


def _is_unsigned_int(value: int) -> bool:
    return isinstance(value, (_Uint32, _Uint64))


def _wrap_int(value: int, *, bits: int, unsigned: bool) -> int:
    if bits == 64:
        return _wrap_u64(value) if unsigned else _wrap_i64(value)
    return _wrap_u32(value) if unsigned else _wrap_i32(value)


def _box_plain_int(value: int) -> int:
    if isinstance(value, _TYPED_INT_CLASSES):
        return value
    return _wrap_i32(value) if -0x80000000 <= value <= 0x7FFFFFFF else _wrap_i64(value)


_FLOAT_TYPES = frozenset(
    {
        "half",
        "float",
        "double",
        "f16",
        "f32",
        "f64",
        "float16_t",
        "float32_t",
        "float64_t",
    }
)
_DOUBLE_TYPES = frozenset({"double", "f64", "float64_t"})
_BOOL_TYPES = frozenset({"bool"})
_INT_TYPE_TAGS = frozenset({"i32", "u32", "i64", "u64"})
_FLOAT_ONLY_UNARY_BUILTINS = frozenset(
    {
        "exp",
        "exp2",
        "log",
        "log2",
        "sin",
        "cos",
        "tan",
        "radians",
        "degrees",
    }
)
_FLOAT_OR_DOUBLE_UNARY_BUILTINS = frozenset(
    {
        "floor",
        "ceil",
        "trunc",
        "round",
        "roundEven",
        "fract",
        "sqrt",
        "inversesqrt",
    }
)
_FLOAT_ONLY_BINARY_BUILTINS = frozenset({"pow"})
_FLOAT_OR_DOUBLE_BINARY_BUILTINS = frozenset({"mod", "step"})
_FLOAT_ONLY_ARG_TYPES = frozenset({"float", "i32", "u32"})
_VECTOR_ELEMENT_TYPES = {
    "ivec2": "int",
    "ivec3": "int",
    "ivec4": "int",
    "int2": "int",
    "int3": "int",
    "int4": "int",
    "uvec2": "uint",
    "uvec3": "uint",
    "uvec4": "uint",
    "uint2": "uint",
    "uint3": "uint",
    "uint4": "uint",
    "vec2": "float",
    "vec3": "float",
    "vec4": "float",
    "float2": "float",
    "float3": "float",
    "float4": "float",
    "dvec2": "double",
    "dvec3": "double",
    "dvec4": "double",
    "bvec2": "bool",
    "bvec3": "bool",
    "bvec4": "bool",
}
_SWIZZLE_GROUPS = ("xyzw", "rgba", "stpq")
_HEX_OR_DEC_UNSIGNED = re.compile(r"\b(0[xX][0-9a-fA-F]+|\d+)[uU]\b")
_FLOAT_SUFFIX = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)(?:[eE][+-]?\d+)?)(?:[lL][fF]|[fF])\b"
)


def _strip_glsl_comments(code: str) -> str:
    def _blank(match: re.Match[str]) -> str:
        text = match.group(0)
        newlines = text.count("\n")
        return "\n" * newlines if newlines else " "

    return _GLSL_COMMENT.sub(_blank, code)


def _normalize_qualifier(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    if text.startswith("glsl_"):
        text = text[len("glsl_") :]
    return text.replace("-", "_")


def _node_has_per_primitive_qualifier(node: Any) -> bool:
    for qualifier in getattr(node, "qualifiers", None) or ():
        if _normalize_qualifier(qualifier) in _PER_PRIMITIVE_QUALIFIERS:
            return True
    for attr in getattr(node, "attributes", None) or ():
        if (
            _normalize_qualifier(getattr(attr, "name", None))
            in _PER_PRIMITIVE_QUALIFIERS
        ):
            return True
    return False


def _has_per_primitive_qualifier(ast: Any, stage_names: set[str]) -> bool:
    if reads_primitive_inputs(ast, stage_names):
        return True
    for var in getattr(ast, "global_variables", None) or ():
        if _node_has_per_primitive_qualifier(var):
            return True
    stages = getattr(ast, "stages", None) or {}
    active_param_types: set[str] = set()
    for raw_stage_name, stage in stages.items():
        normalized = normalize_stage_name(raw_stage_name)
        if stage_names and normalized not in stage_names:
            continue
        for var in getattr(stage, "local_variables", None) or ():
            if _node_has_per_primitive_qualifier(var):
                return True
        entry = getattr(stage, "entry_point", None)
        for param in getattr(entry, "parameters", None) or ():
            if _node_has_per_primitive_qualifier(param):
                return True
            active_param_types.update(_type_names(getattr(param, "param_type", None)))
    if active_param_types:
        structs_by_name = {
            struct.name: struct
            for struct in iter_structs(ast)
            if isinstance(struct, crossgl_ast.StructNode) and struct.name
        }
        seen_structs: set[str] = set()
        pending_structs = list(active_param_types)
        while pending_structs:
            struct_name = pending_structs.pop()
            if struct_name in seen_structs or struct_name not in structs_by_name:
                continue
            seen_structs.add(struct_name)
            struct = structs_by_name[struct_name]
            for member in getattr(struct, "members", None) or ():
                if _node_has_per_primitive_qualifier(member):
                    return True
                pending_structs.extend(
                    _type_names(getattr(member, "member_type", None))
                )
    return False


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_float(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value)


def _is_numeric(value: Any) -> bool:
    return _is_exact_int(value) or _is_finite_float(value)


def _type_name(node: Any) -> str | None:
    if isinstance(node, str):
        return node
    if node is None:
        return None
    name = getattr(node, "name", None)
    if isinstance(name, str):
        return name
    identifier = getattr(node, "identifier", None)
    if isinstance(identifier, str):
        return identifier
    return None


def _normalized_type(type_name: Any) -> str:
    return "".join(str(_type_name(type_name) or "").split()).lower()


def _value_scalar_type(value: Any) -> str | None:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, _Int32):
        return "i32"
    if isinstance(value, _Uint32):
        return "u32"
    if isinstance(value, _Int64):
        return "i64"
    if isinstance(value, _Uint64):
        return "u64"
    if _is_exact_int(value):
        return "i32" if -0x80000000 <= value <= 0x7FFFFFFF else "i64"
    if _is_finite_float(value):
        return "float"
    return None


def _canonical_scalar_type(type_name: Any) -> str | None:
    normalized = _normalized_type(type_name)
    if normalized in _SIGNED_INT32_TYPES:
        return "i32"
    if normalized in _UNSIGNED_INT32_TYPES:
        return "u32"
    if normalized in _SIGNED_INT64_TYPES:
        return "i64"
    if normalized in _UNSIGNED_INT64_TYPES:
        return "u64"
    if normalized in _DOUBLE_TYPES:
        return "double"
    if normalized in _FLOAT_TYPES:
        return "float"
    if normalized in _BOOL_TYPES:
        return "bool"
    return None


def _common_glsl_type(t1: str | None, t2: str | None) -> str | None:
    """Common scalar result type under the GLSL 4.60 §4.1.10 / §5.7 conversion lattice."""
    if t1 is None or t2 is None:
        return None
    if t1 == t2:
        return t1
    if "bool" in (t1, t2):
        return None
    pair = {t1, t2}
    if "double" in pair:
        return "double"
    if "float" in pair:
        return "float"
    if "u64" in pair:
        return "u64"
    if "i64" in pair and pair <= {"i64", "i32", "u32"}:
        return "i64"
    if pair == {"u32", "i32"}:
        return "u32"
    return None


def _convert_to_scalar_type(
    value: int | float | bool, tag: str
) -> int | float | bool | None:
    if tag == "i32":
        return _wrap_i32(int(value))
    if tag == "u32":
        return _wrap_u32(int(value))
    if tag == "i64":
        return _wrap_i64(int(value))
    if tag == "u64":
        return _wrap_u64(int(value))
    if tag in {"float", "double"}:
        converted = float(value)
        return converted if math.isfinite(converted) else None
    if tag == "bool":
        return bool(value)
    return None


def _infer_unary_op_type(operator: str | None, operand_type: str | None) -> str | None:
    if operator is None or operand_type is None:
        return None
    if operator == "!":
        return "bool" if operand_type == "bool" else None
    if operator in {"+", "-"}:
        return operand_type if operand_type != "bool" else None
    if operator == "~":
        return operand_type if operand_type in _INT_TYPE_TAGS else None
    return None


def _infer_binary_op_type(
    operator: str | None, left_type: str | None, right_type: str | None
) -> str | None:
    if operator is None or left_type is None or right_type is None:
        return None
    if operator in {"==", "!="}:
        return (
            "bool"
            if (
                left_type == right_type
                or _common_glsl_type(left_type, right_type) is not None
            )
            else None
        )
    if operator in {"<", "<=", ">", ">="}:
        return (
            "bool"
            if (
                left_type != "bool"
                and right_type != "bool"
                and _common_glsl_type(left_type, right_type) is not None
            )
            else None
        )
    if operator in {"&&", "||", "^^", "and", "or"}:
        return "bool" if (left_type == "bool" and right_type == "bool") else None
    if operator in {"<<", ">>"}:
        return (
            left_type
            if (left_type in _INT_TYPE_TAGS and right_type in _INT_TYPE_TAGS)
            else None
        )
    if operator in {"&", "|", "^", "%"}:
        common = _common_glsl_type(left_type, right_type)
        return common if common in _INT_TYPE_TAGS else None
    if operator in {"+", "-", "*", "/"}:
        return _common_glsl_type(left_type, right_type)
    return None


def _infer_builtin_call_type(
    func_name: str | None, arg_types: list[str | None]
) -> str | None:
    if not func_name:
        return None
    if len(arg_types) == 1:
        ctor_type = _canonical_scalar_type(func_name)
        if ctor_type is not None:
            return ctor_type
    if not arg_types or any(arg_type is None for arg_type in arg_types):
        return None
    if len(arg_types) == 1:
        arg_type = arg_types[0]
        if func_name in {"abs", "sign"}:
            if arg_type == "bool":
                return None
            if arg_type == "u32":
                return "float"
            if arg_type == "u64":
                return "double"
            return arg_type
        if func_name in _FLOAT_ONLY_UNARY_BUILTINS:
            return "float" if arg_type in _FLOAT_ONLY_ARG_TYPES else None
        if func_name in _FLOAT_OR_DOUBLE_UNARY_BUILTINS:
            if arg_type == "bool":
                return None
            return "double" if arg_type == "double" else "float"
        return None
    if len(arg_types) == 2:
        if func_name in {"min", "max"}:
            common = _common_glsl_type(arg_types[0], arg_types[1])
            return common if common != "bool" else None
        if func_name in _FLOAT_ONLY_BINARY_BUILTINS:
            return (
                "float"
                if all(arg_type in _FLOAT_ONLY_ARG_TYPES for arg_type in arg_types)
                else None
            )
        if func_name in _FLOAT_OR_DOUBLE_BINARY_BUILTINS:
            if "bool" in arg_types:
                return None
            return "double" if "double" in arg_types else "float"
        return None
    if len(arg_types) == 3:
        if func_name == "clamp":
            common = _common_glsl_type(
                _common_glsl_type(arg_types[0], arg_types[1]), arg_types[2]
            )
            return common if common != "bool" else None
        if func_name == "mix":
            if arg_types[2] == "bool":
                if "bool" in (arg_types[0], arg_types[1]):
                    return None
                return _common_glsl_type(arg_types[0], arg_types[1])
            if "bool" in arg_types:
                return None
            return "double" if "double" in arg_types else "float"
        if func_name == "fma":
            if "bool" in arg_types:
                return None
            return "double" if "double" in arg_types else "float"
    return None


def _coerce_constant_value(
    type_name: Any, value: Any, *, explicit: bool
) -> int | float | bool | None:
    if value is None:
        return None
    normalized = _normalized_type(type_name)
    if normalized in _SIGNED_INT32_TYPES:
        if _is_exact_int(value):
            return _wrap_i32(value)
        if explicit and isinstance(value, bool):
            return _Int32(int(value))
        if explicit and _is_finite_float(value):
            truncated = math.trunc(value)
            return _Int32(truncated) if -0x80000000 <= truncated <= 0x7FFFFFFF else None
        return None
    if normalized in _SIGNED_INT64_TYPES:
        if _is_exact_int(value):
            return _wrap_i64(value)
        if explicit and isinstance(value, bool):
            return _Int64(int(value))
        if explicit and _is_finite_float(value):
            truncated = math.trunc(value)
            return (
                _Int64(truncated)
                if -0x8000000000000000 <= truncated <= 0x7FFFFFFFFFFFFFFF
                else None
            )
        return None
    if normalized in _UNSIGNED_INT32_TYPES:
        if _is_exact_int(value):
            return _wrap_u32(value)
        if explicit and isinstance(value, bool):
            return _Uint32(int(value))
        if explicit and _is_finite_float(value) and value >= 0.0:
            truncated = math.trunc(value)
            return _Uint32(truncated) if 0 <= truncated <= 0xFFFFFFFF else None
        return None
    if normalized in _UNSIGNED_INT64_TYPES:
        if _is_exact_int(value):
            return _wrap_u64(value)
        if explicit and isinstance(value, bool):
            return _Uint64(int(value))
        if explicit and _is_finite_float(value) and value >= 0.0:
            truncated = math.trunc(value)
            return _Uint64(truncated) if 0 <= truncated <= 0xFFFFFFFFFFFFFFFF else None
        return None
    if normalized in _FLOAT_TYPES:
        if _is_finite_float(value):
            return value
        if _is_exact_int(value):
            converted = float(value)
            return converted if math.isfinite(converted) else None
        if explicit and isinstance(value, bool):
            return 1.0 if value else 0.0
        return None
    if normalized in _BOOL_TYPES:
        if isinstance(value, bool):
            return value
        if explicit and _is_numeric(value):
            return bool(value)
        return None
    return None


def _glsl_int_div(left: int, right: int) -> int | None:
    if right == 0:
        return None
    quotient = abs(left) // abs(right)
    return -quotient if (left < 0) != (right < 0) else quotient


def _glsl_int_mod(left: int, right: int) -> int | None:
    quotient = _glsl_int_div(left, right)
    if quotient is None:
        return None
    return left - quotient * right


def _glsl_round(value: float) -> float:
    """GLSL ``round`` matching glslang's half-away-from-zero constant folding."""
    truncated = math.trunc(value)
    if abs(value - truncated) >= 0.5:
        return float(truncated + (1 if value >= 0.0 else -1))
    return float(truncated)


def _eval_unary_op(operator: str | None, operand: Any) -> int | float | bool | None:
    if operand is None or operator is None:
        return None
    if operator == "+" and _is_numeric(operand):
        return operand
    if operator == "-" and _is_numeric(operand):
        if _is_exact_int(operand):
            return _wrap_int(
                -int(operand),
                bits=_int_bits(operand),
                unsigned=_is_unsigned_int(operand),
            )
        return -operand
    if operator == "~" and _is_exact_int(operand):
        return _wrap_int(
            ~int(operand),
            bits=_int_bits(operand),
            unsigned=_is_unsigned_int(operand),
        )
    if operator == "!" and isinstance(operand, bool):
        return not operand
    return None


def _eval_binary_op(
    operator: str | None, left: Any, right: Any
) -> int | float | bool | None:
    if left is None or right is None or operator is None:
        return None
    if operator in {"==", "!="}:
        if isinstance(left, bool) != isinstance(right, bool):
            return None
        if _is_exact_int(left) and _is_exact_int(right):
            bits = max(_int_bits(left), _int_bits(right))
            unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
            lval = int(_wrap_int(left, bits=bits, unsigned=unsigned))
            rval = int(_wrap_int(right, bits=bits, unsigned=unsigned))
            return (lval == rval) if operator == "==" else (lval != rval)
        if _is_numeric(left) and _is_numeric(right):
            left, right = float(left), float(right)
        return (left == right) if operator == "==" else (left != right)
    if operator in {"<", "<=", ">", ">="}:
        if not (_is_numeric(left) and _is_numeric(right)):
            return None
        if _is_exact_int(left) and _is_exact_int(right):
            bits = max(_int_bits(left), _int_bits(right))
            unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
            left = int(_wrap_int(left, bits=bits, unsigned=unsigned))
            right = int(_wrap_int(right, bits=bits, unsigned=unsigned))
        else:
            left = float(left)
            right = float(right)
        if operator == "<":
            return left < right
        if operator == "<=":
            return left <= right
        if operator == ">":
            return left > right
        return left >= right
    if operator == "^^":
        if isinstance(left, bool) and isinstance(right, bool):
            return left != right
        return None
    if operator in {"<<", ">>"}:
        if not (_is_exact_int(left) and _is_exact_int(right)):
            return None
        left_bits = _int_bits(left)
        left_unsigned = _is_unsigned_int(left)
        shift = int(
            _wrap_int(right, bits=_int_bits(right), unsigned=_is_unsigned_int(right))
        )
        if not 0 <= shift < left_bits:
            return None
        lval = int(_wrap_int(left, bits=left_bits, unsigned=left_unsigned))
        shifted = (lval << shift) if operator == "<<" else (lval >> shift)
        return _wrap_int(shifted, bits=left_bits, unsigned=left_unsigned)
    if operator in {"&", "|", "^", "%"}:
        if not (_is_exact_int(left) and _is_exact_int(right)):
            return None
        bits = max(_int_bits(left), _int_bits(right))
        unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
        lval = int(_wrap_int(left, bits=bits, unsigned=unsigned))
        rval = int(_wrap_int(right, bits=bits, unsigned=unsigned))
        if operator == "&":
            return _wrap_int(lval & rval, bits=bits, unsigned=unsigned)
        if operator == "|":
            return _wrap_int(lval | rval, bits=bits, unsigned=unsigned)
        if operator == "^":
            return _wrap_int(lval ^ rval, bits=bits, unsigned=unsigned)
        if rval == 0:
            return None
        rem = (lval % rval) if unsigned else _glsl_int_mod(lval, rval)
        return None if rem is None else _wrap_int(rem, bits=bits, unsigned=unsigned)
    if operator in {"+", "-", "*", "/"}:
        if not (_is_numeric(left) and _is_numeric(right)):
            return None
        if _is_exact_int(left) and _is_exact_int(right):
            bits = max(_int_bits(left), _int_bits(right))
            unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
            lval = int(_wrap_int(left, bits=bits, unsigned=unsigned))
            rval = int(_wrap_int(right, bits=bits, unsigned=unsigned))
            if operator == "+":
                return _wrap_int(lval + rval, bits=bits, unsigned=unsigned)
            if operator == "-":
                return _wrap_int(lval - rval, bits=bits, unsigned=unsigned)
            if operator == "*":
                return _wrap_int(lval * rval, bits=bits, unsigned=unsigned)
            if rval == 0:
                return None
            quot = (lval // rval) if unsigned else _glsl_int_div(lval, rval)
            return (
                None if quot is None else _wrap_int(quot, bits=bits, unsigned=unsigned)
            )
        fleft, fright = float(left), float(right)
        try:
            if operator == "+":
                result = fleft + fright
            elif operator == "-":
                result = fleft - fright
            elif operator == "*":
                result = fleft * fright
            else:
                if fright == 0.0:
                    return None
                result = fleft / fright
        except OverflowError:
            return None
        return result if math.isfinite(result) else None
    return None


def _eval_builtin_call(
    func_name: str | None, args: list[Any]
) -> int | float | bool | None:
    if not func_name or any(arg is None for arg in args):
        return None
    if len(args) == 1:
        coerced = _coerce_constant_value(func_name, args[0], explicit=True)
        if coerced is not None or _normalized_type(func_name) in (
            _SIGNED_INT_TYPES | _UNSIGNED_INT_TYPES | _FLOAT_TYPES | _BOOL_TYPES
        ):
            return coerced
        arg = args[0]
        if not _is_numeric(arg):
            return None
        if func_name == "abs":
            if _is_unsigned_int(arg):
                return abs(float(int(arg)))
            if _is_exact_int(arg):
                return _wrap_int(abs(int(arg)), bits=_int_bits(arg), unsigned=False)
            return abs(arg)
        if func_name == "sign":
            if _is_unsigned_int(arg):
                return 1.0 if int(arg) > 0 else 0.0
            if _is_exact_int(arg):
                sign_val = 1 if arg > 0 else (-1 if arg < 0 else 0)
                return _wrap_int(sign_val, bits=_int_bits(arg), unsigned=False)
            return 1.0 if arg > 0.0 else (-1.0 if arg < 0.0 else 0.0)
        fval = float(arg)
        try:
            if func_name == "floor":
                result = float(math.floor(fval))
            elif func_name == "ceil":
                result = float(math.ceil(fval))
            elif func_name == "trunc":
                result = float(math.trunc(fval))
            elif func_name == "round":
                result = _glsl_round(fval)
            elif func_name == "roundEven":
                result = float(round(fval))
            elif func_name == "fract":
                result = fval - float(math.floor(fval))
            elif func_name == "sqrt":
                result = math.sqrt(fval) if fval >= 0.0 else math.nan
            elif func_name == "inversesqrt":
                result = (1.0 / math.sqrt(fval)) if fval > 0.0 else math.nan
            elif func_name == "exp":
                result = math.exp(fval)
            elif func_name == "exp2":
                result = math.pow(2.0, fval)
            elif func_name == "log":
                result = math.log(fval) if fval > 0.0 else math.nan
            elif func_name == "log2":
                result = math.log2(fval) if fval > 0.0 else math.nan
            elif func_name == "sin":
                result = math.sin(fval)
            elif func_name == "cos":
                result = math.cos(fval)
            elif func_name == "tan":
                result = math.tan(fval)
            elif func_name == "radians":
                result = math.radians(fval)
            elif func_name == "degrees":
                result = math.degrees(fval)
            else:
                return None
        except (OverflowError, ValueError):
            return None
        return result if math.isfinite(result) else None

    if len(args) == 2:
        left, right = args
        if not (_is_numeric(left) and _is_numeric(right)):
            return None
        if func_name == "min":
            if _is_exact_int(left) and _is_exact_int(right):
                bits = max(_int_bits(left), _int_bits(right))
                unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
                lval = int(_wrap_int(left, bits=bits, unsigned=unsigned))
                rval = int(_wrap_int(right, bits=bits, unsigned=unsigned))
                return _wrap_int(min(lval, rval), bits=bits, unsigned=unsigned)
            return min(float(left), float(right))
        if func_name == "max":
            if _is_exact_int(left) and _is_exact_int(right):
                bits = max(_int_bits(left), _int_bits(right))
                unsigned = _is_unsigned_int(left) or _is_unsigned_int(right)
                lval = int(_wrap_int(left, bits=bits, unsigned=unsigned))
                rval = int(_wrap_int(right, bits=bits, unsigned=unsigned))
                return _wrap_int(max(lval, rval), bits=bits, unsigned=unsigned)
            return max(float(left), float(right))
        fleft, fright = float(left), float(right)
        try:
            if func_name == "mod":
                if fright == 0.0:
                    return None
                result = fleft - fright * math.floor(fleft / fright)
            elif func_name == "pow":
                result = math.pow(fleft, fright)
            elif func_name == "step":
                result = 0.0 if fright < fleft else 1.0
            else:
                return None
        except (OverflowError, ValueError):
            return None
        return result if math.isfinite(result) else None

    if len(args) == 3:
        first, second, third = args
        if func_name == "clamp":
            if not (_is_numeric(first) and _is_numeric(second) and _is_numeric(third)):
                return None
            if _is_exact_int(first) and _is_exact_int(second) and _is_exact_int(third):
                bits = max(_int_bits(first), _int_bits(second), _int_bits(third))
                unsigned = (
                    _is_unsigned_int(first)
                    or _is_unsigned_int(second)
                    or _is_unsigned_int(third)
                )
                fval = int(_wrap_int(first, bits=bits, unsigned=unsigned))
                sval = int(_wrap_int(second, bits=bits, unsigned=unsigned))
                tval = int(_wrap_int(third, bits=bits, unsigned=unsigned))
                return _wrap_int(
                    min(max(fval, sval), tval), bits=bits, unsigned=unsigned
                )
            return min(max(float(first), float(second)), float(third))
        if func_name == "mix":
            if not (_is_numeric(first) and _is_numeric(second)):
                return None
            if isinstance(third, bool):
                common_type = _common_glsl_type(
                    _value_scalar_type(first), _value_scalar_type(second)
                )
                if common_type is None:
                    return None
                return _convert_to_scalar_type(second if third else first, common_type)
            if not _is_numeric(third):
                return None
            try:
                result = float(first) * (1.0 - float(third)) + float(second) * float(
                    third
                )
            except OverflowError:
                return None
            return result if math.isfinite(result) else None
        if func_name == "fma":
            if not (_is_numeric(first) and _is_numeric(second) and _is_numeric(third)):
                return None
            try:
                result = float(first) * float(second) + float(third)
            except OverflowError:
                return None
            return result if math.isfinite(result) else None
    return None


def _swizzle_index(component: Any) -> int | None:
    if not isinstance(component, str) or len(component) != 1:
        return None
    for group in _SWIZZLE_GROUPS:
        idx = group.find(component)
        if idx != -1:
            return idx
    return None


def _swizzle_parts(expr: Any) -> tuple[int, str, list[Any]] | None:
    components = getattr(expr, "member", None)
    vector_expr = getattr(expr, "object_expr", None)
    if components is None:
        components = getattr(expr, "components", None)
        vector_expr = getattr(expr, "vector_expr", None)
    index = _swizzle_index(components)
    if index is None or vector_expr is None:
        return None
    class_name = vector_expr.__class__.__name__
    if "FunctionCall" in class_name:
        vec_type = _type_name(
            getattr(vector_expr, "function", getattr(vector_expr, "name", None))
        )
        args = list(
            getattr(vector_expr, "arguments", getattr(vector_expr, "args", [])) or ()
        )
    elif "Constructor" in class_name:
        vec_type = _type_name(getattr(vector_expr, "constructor_type", None))
        args = list(getattr(vector_expr, "arguments", ()) or ())
    else:
        return None
    element_type = _VECTOR_ELEMENT_TYPES.get(vec_type or "")
    if element_type is None or not args:
        return None
    return index, element_type, args


def _eval_swizzle(expr: Any, constants: dict[str, Any]) -> int | float | bool | None:
    parts = _swizzle_parts(expr)
    if parts is None:
        return None
    index, element_type, args = parts
    arg = args[0] if len(args) == 1 else (args[index] if index < len(args) else None)
    if arg is None:
        return None
    return _coerce_constant_value(
        element_type, _eval_constant_value(arg, constants), explicit=True
    )


def _normalize_text_constant(text: str) -> str:
    normalized = _FLOAT_SUFFIX.sub(r"\1", text)
    return _HEX_OR_DEC_UNSIGNED.sub(r"uint(\1)", normalized)


_PY_UNARY_OPS = {
    py_ast.UAdd: "+",
    py_ast.USub: "-",
    py_ast.Invert: "~",
    py_ast.Not: "!",
}
_PY_BINARY_OPS = {
    py_ast.Add: "+",
    py_ast.Sub: "-",
    py_ast.Mult: "*",
    py_ast.Div: "/",
    py_ast.FloorDiv: "/",
    py_ast.Mod: "%",
    py_ast.LShift: "<<",
    py_ast.RShift: ">>",
    py_ast.BitAnd: "&",
    py_ast.BitOr: "|",
    py_ast.BitXor: "^",
}
_PY_COMPARE_OPS = {
    py_ast.Eq: "==",
    py_ast.NotEq: "!=",
    py_ast.Lt: "<",
    py_ast.LtE: "<=",
    py_ast.Gt: ">",
    py_ast.GtE: ">=",
}


def _infer_py_scalar_type(node: py_ast.AST, constants: dict[str, Any]) -> str | None:
    if isinstance(node, py_ast.Constant):
        value = node.value
        if isinstance(value, bool):
            return "bool"
        if _is_exact_int(value):
            return _value_scalar_type(_box_plain_int(value))
        if _is_finite_float(value):
            return "float"
        return None
    if isinstance(node, py_ast.Name):
        if node.id in {"true", "false"}:
            return "bool"
        return _value_scalar_type(constants.get(node.id))
    if isinstance(node, py_ast.UnaryOp):
        return _infer_unary_op_type(
            _PY_UNARY_OPS.get(type(node.op)),
            _infer_py_scalar_type(node.operand, constants),
        )
    if isinstance(node, py_ast.BinOp):
        return _infer_binary_op_type(
            _PY_BINARY_OPS.get(type(node.op)),
            _infer_py_scalar_type(node.left, constants),
            _infer_py_scalar_type(node.right, constants),
        )
    if isinstance(node, py_ast.Compare) and len(node.ops) == 1:
        return _infer_binary_op_type(
            _PY_COMPARE_OPS.get(type(node.ops[0])),
            _infer_py_scalar_type(node.left, constants),
            _infer_py_scalar_type(node.comparators[0], constants),
        )
    if isinstance(node, py_ast.IfExp):
        return _common_glsl_type(
            _infer_py_scalar_type(node.body, constants),
            _infer_py_scalar_type(node.orelse, constants),
        )
    if isinstance(node, py_ast.Call) and isinstance(node.func, py_ast.Name):
        if node.keywords:
            return None
        return _infer_builtin_call_type(
            node.func.id,
            [_infer_py_scalar_type(arg, constants) for arg in node.args],
        )
    return None


def _infer_text_scalar_type(text: str, constants: dict[str, Any]) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped in {"true", "false"}:
        return "bool"
    if stripped in constants:
        return _value_scalar_type(constants[stripped])
    try:
        root = py_ast.parse(_normalize_text_constant(stripped), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    return _infer_py_scalar_type(root, constants)


def _infer_scalar_type(expr: Any, constants: dict[str, Any]) -> str | None:
    """Statically infer a GLSL scalar type tag without evaluating subexpressions."""
    if expr is None:
        return None
    if isinstance(expr, bool):
        return "bool"
    if _is_exact_int(expr):
        return _value_scalar_type(expr)
    if _is_finite_float(expr):
        return "float"
    if isinstance(expr, str):
        return _infer_text_scalar_type(expr, constants)

    class_name = expr.__class__.__name__
    if "Assignment" in class_name:
        return None
    if ("Literal" in class_name or "Number" in class_name) and hasattr(expr, "value"):
        literal_type = _type_name(getattr(expr, "literal_type", None))
        if literal_type is not None:
            canonical = _canonical_scalar_type(literal_type)
            if canonical is not None:
                return canonical
        return _infer_scalar_type(expr.value, constants)

    name = getattr(expr, "name", None)
    if isinstance(name, str) and (
        "Identifier" in class_name or not hasattr(expr, "arguments")
    ):
        if name in {"true", "false"}:
            return "bool"
        if name in constants:
            return _value_scalar_type(constants[name])
        return None

    if "UnaryOp" in class_name:
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        return _infer_unary_op_type(
            operator, _infer_scalar_type(getattr(expr, "operand", None), constants)
        )

    if "TernaryOp" in class_name:
        return _common_glsl_type(
            _infer_scalar_type(getattr(expr, "true_expr", None), constants),
            _infer_scalar_type(getattr(expr, "false_expr", None), constants),
        )

    if "BinaryOp" in class_name:
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        return _infer_binary_op_type(
            operator,
            _infer_scalar_type(getattr(expr, "left", None), constants),
            _infer_scalar_type(getattr(expr, "right", None), constants),
        )

    if "Cast" in class_name:
        return _canonical_scalar_type(getattr(expr, "target_type", None))

    if "Constructor" in class_name:
        return _canonical_scalar_type(getattr(expr, "constructor_type", None))

    if "FunctionCall" in class_name:
        func_name = _type_name(getattr(expr, "function", getattr(expr, "name", None)))
        args = list(getattr(expr, "arguments", getattr(expr, "args", ())) or ())
        if len(args) == 1:
            ctor_type = _canonical_scalar_type(func_name)
            if ctor_type is not None:
                return ctor_type
        return _infer_builtin_call_type(
            func_name, [_infer_scalar_type(arg, constants) for arg in args]
        )

    if "MemberAccess" in class_name or "Swizzle" in class_name:
        parts = _swizzle_parts(expr)
        return _canonical_scalar_type(parts[1]) if parts is not None else None

    return None


def _eval_text_constant(
    text: str, constants: dict[str, Any]
) -> int | float | bool | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped == "true":
        return True
    if stripped == "false":
        return False
    if stripped in constants:
        return constants[stripped]
    try:
        root = py_ast.parse(_normalize_text_constant(stripped), mode="eval").body
    except (SyntaxError, ValueError):
        return None

    def _eval_py(node: py_ast.AST) -> int | float | bool | None:
        if isinstance(node, py_ast.Constant):
            value = node.value
            if isinstance(value, bool):
                return value
            if _is_exact_int(value):
                return _box_plain_int(value)
            if _is_finite_float(value):
                return value
            return None
        if isinstance(node, py_ast.Name):
            if node.id == "true":
                return True
            if node.id == "false":
                return False
            return constants.get(node.id)
        if isinstance(node, py_ast.UnaryOp):
            operand = _eval_py(node.operand)
            return _eval_unary_op(_PY_UNARY_OPS.get(type(node.op)), operand)
        if isinstance(node, py_ast.BinOp):
            left = _eval_py(node.left)
            right = _eval_py(node.right)
            return _eval_binary_op(_PY_BINARY_OPS.get(type(node.op)), left, right)
        if isinstance(node, py_ast.Compare) and len(node.ops) == 1:
            left = _eval_py(node.left)
            right = _eval_py(node.comparators[0])
            return _eval_binary_op(_PY_COMPARE_OPS.get(type(node.ops[0])), left, right)
        if isinstance(node, py_ast.IfExp):
            cond = _eval_py(node.test)
            if not isinstance(cond, bool) and not _is_exact_int(cond):
                return None
            live_node, dead_node = (
                (node.body, node.orelse) if cond else (node.orelse, node.body)
            )
            live_val = _eval_py(live_node)
            if live_val is None:
                return None
            live_type = _value_scalar_type(live_val)
            if (
                live_type == "float"
                and _infer_py_scalar_type(live_node, constants) == "double"
            ):
                live_type = "double"
            dead_type = _infer_py_scalar_type(dead_node, constants)
            common_type = _common_glsl_type(live_type, dead_type)
            if common_type is None:
                return None
            return _convert_to_scalar_type(live_val, common_type)
        if isinstance(node, py_ast.Call) and isinstance(node.func, py_ast.Name):
            if node.keywords:
                return None
            evaluated_args = [_eval_py(arg) for arg in node.args]
            return _eval_builtin_call(node.func.id, evaluated_args)
        return None

    return _eval_py(root)


def _eval_constant_value(
    expr: Any, constants: dict[str, Any]
) -> int | float | bool | None:
    if expr is None:
        return None
    if isinstance(expr, bool):
        return expr
    if _is_exact_int(expr):
        return _box_plain_int(expr)
    if _is_finite_float(expr):
        return expr
    if isinstance(expr, str):
        return _eval_text_constant(expr, constants)

    class_name = expr.__class__.__name__
    if "Assignment" in class_name:
        return None
    if ("Literal" in class_name or "Number" in class_name) and hasattr(expr, "value"):
        parsed = _eval_constant_value(expr.value, constants)
        if parsed is None:
            return None
        literal_type = _type_name(getattr(expr, "literal_type", None))
        if literal_type is not None:
            coerced = _coerce_constant_value(literal_type, parsed, explicit=True)
            if coerced is not None:
                return coerced
        return parsed

    name = getattr(expr, "name", None)
    if isinstance(name, str) and (
        "Identifier" in class_name or not hasattr(expr, "arguments")
    ):
        if name == "true":
            return True
        if name == "false":
            return False
        if name in constants:
            return constants[name]

    if "UnaryOp" in class_name:
        operand = _eval_constant_value(getattr(expr, "operand", None), constants)
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        return _eval_unary_op(operator, operand)

    if "TernaryOp" in class_name:
        cond = _eval_constant_value(getattr(expr, "condition", None), constants)
        if not isinstance(cond, bool) and not _is_exact_int(cond):
            return None
        if cond:
            live_expr = getattr(expr, "true_expr", None)
            dead_expr = getattr(expr, "false_expr", None)
        else:
            live_expr = getattr(expr, "false_expr", None)
            dead_expr = getattr(expr, "true_expr", None)
        live_val = _eval_constant_value(live_expr, constants)
        if live_val is None:
            return None
        live_type = _value_scalar_type(live_val)
        if (
            live_type == "float"
            and _infer_scalar_type(live_expr, constants) == "double"
        ):
            live_type = "double"
        dead_type = _infer_scalar_type(dead_expr, constants)
        common_type = _common_glsl_type(live_type, dead_type)
        if common_type is None:
            return None
        return _convert_to_scalar_type(live_val, common_type)

    if "BinaryOp" in class_name:
        operator = getattr(expr, "operator", getattr(expr, "op", None))
        left = _eval_constant_value(getattr(expr, "left", None), constants)
        if left is None:
            return None
        if operator in {"&&", "and"}:
            if not isinstance(left, bool):
                return None
            if not left:
                return False
            right = _eval_constant_value(getattr(expr, "right", None), constants)
            return right if isinstance(right, bool) else None
        if operator in {"||", "or"}:
            if not isinstance(left, bool):
                return None
            if left:
                return True
            right = _eval_constant_value(getattr(expr, "right", None), constants)
            return right if isinstance(right, bool) else None
        right = _eval_constant_value(getattr(expr, "right", None), constants)
        return _eval_binary_op(operator, left, right)

    if "Cast" in class_name:
        target_type = getattr(expr, "target_type", None)
        value = _eval_constant_value(getattr(expr, "expression", None), constants)
        return _coerce_constant_value(target_type, value, explicit=True)

    if "Constructor" in class_name:
        ctor_name = _type_name(getattr(expr, "constructor_type", None))
        args = [
            _eval_constant_value(arg, constants)
            for arg in getattr(expr, "arguments", ()) or ()
        ]
        return _eval_builtin_call(ctor_name, args)

    if "FunctionCall" in class_name:
        func_name = _type_name(getattr(expr, "function", getattr(expr, "name", None)))
        args = [
            _eval_constant_value(arg, constants)
            for arg in getattr(expr, "arguments", getattr(expr, "args", ())) or ()
        ]
        return _eval_builtin_call(func_name, args)

    if "MemberAccess" in class_name or "Swizzle" in class_name:
        return _eval_swizzle(expr, constants)

    return None


def collect_glsl_constant_values(ast: Any) -> dict[str, int | float | bool]:
    """Collect compile-time scalar constants from ``ast`` (including float/bool chains and math built-ins).

    Specialization constants contribute their default values because OpenGL GLSL compiles the ``#else``
    branch with those defaults; specialization constants without a default stay unresolved.
    """
    declarations: list[tuple[str, Any, Any]] = []
    for const in getattr(ast, "constants", None) or ():
        name = getattr(const, "name", None)
        if name:
            declarations.append(
                (
                    name,
                    getattr(const, "const_type", None),
                    getattr(const, "value", None),
                )
            )
    for var in getattr(ast, "global_variables", None) or ():
        qualifiers = {str(q).lower() for q in getattr(var, "qualifiers", None) or ()}
        name = getattr(var, "name", None)
        if name and "const" in qualifiers:
            declarations.append(
                (
                    name,
                    getattr(var, "var_type", None),
                    getattr(var, "initial_value", None),
                )
            )

    resolved: dict[str, int | float | bool] = {}
    pending = declarations
    changed = True
    while changed:
        changed = False
        remaining: list[tuple[str, Any, Any]] = []
        for name, const_type, value_expr in pending:
            if name in resolved or value_expr is None:
                continue
            evaluated = _eval_constant_value(value_expr, resolved)
            if evaluated is None:
                remaining.append((name, const_type, value_expr))
                continue
            type_str = _type_name(const_type)
            if type_str is not None:
                coerced = _coerce_constant_value(type_str, evaluated, explicit=False)
                if coerced is None:
                    continue
                evaluated = coerced
            resolved[name] = evaluated
            changed = True
        pending = remaining
    return resolved


def evaluate_glsl_constant_int(
    expr: Any, constants: dict[str, Any] | None = None
) -> int | None:
    """Evaluate a GLSL compile-time constant expression to an exact ``int``, or ``None``."""
    value = _eval_constant_value(expr, constants or {})
    return int(value) if _is_exact_int(value) else None


def opengl_combined_texture_image_units_limit(codegen) -> int:
    """Guaranteed ``gl_MaxCombinedTextureImageUnits`` ceiling for ``codegen``'s active GLSL version."""
    version_line = getattr(codegen, "current_glsl_version_line", "")
    if (
        codegen.glsl_version_is_es(version_line)
        and (codegen.glsl_version_number(version_line) or 0) < 320
    ):
        return OPENGL_ES_310_MAX_COMBINED_TEXTURE_IMAGE_UNITS
    return OPENGL_MAX_COMBINED_TEXTURE_IMAGE_UNITS


def _is_vulkan_only_glsl(codegen, ast, target_stage, code: str) -> bool:
    if _VULKAN_ONLY_EXTENSION.search(_strip_glsl_comments(code)):
        return True
    stage_names = codegen.glsl_stage_names(ast, target_stage)
    vulkan_only_stages = codegen.RAY_STAGE_NAMES | codegen.MESH_STAGE_NAMES
    if stage_names and stage_names <= vulkan_only_stages:
        return True
    return _has_per_primitive_qualifier(ast, stage_names)


def validate_opengl_sampler_bindings(codegen, ast, target_stage, code: str) -> None:
    """Refuse OpenGL GLSL texture/sampler bindings that reach or exceed ``gl_MaxCombinedTextureImageUnits``."""
    if not codegen.should_emit_resource_binding_layouts():
        return
    if _is_vulkan_only_glsl(codegen, ast, target_stage, code):
        return
    limit = opengl_combined_texture_image_units_limit(codegen)
    unresolved_key = getattr(codegen, "GLSL_UNRESOLVED_EXTENT_KEY", "_unresolvedExtent")
    for record in getattr(codegen, "glsl_resource_binding_records", None) or ():
        if record.get("namespace") != "texture":
            continue
        binding = int(record["binding"])
        name = record.get("name") or record.get("glslName") or "<unnamed>"
        unresolved_extent = record.get(unresolved_key)
        if unresolved_extent is not None:
            raise OpenGLRefusal(
                f"OpenGL GLSL cannot verify sampler array '{name}' at texture "
                f"binding {binding} against gl_MaxCombinedTextureImageUnits "
                f"({limit}): array extent '{unresolved_extent}' does not "
                "evaluate to a positive compile-time integer; use a "
                f"compile-time integer extent whose bindings stay below "
                f"{limit}, or target Vulkan SPIR-V"
            )
        count = max(int(record.get("count") or 1), 1)
        end = binding + count
        if end <= limit:
            continue
        if count > 1:
            raise OpenGLRefusal(
                f"OpenGL GLSL cannot place sampler array '{name}' at texture "
                f"binding {binding}-{end - 1} ({count} units): unit {end - 1} "
                f"reaches or exceeds gl_MaxCombinedTextureImageUnits ({limit}); "
                f"reduce the array size or binding below {limit}, or target "
                "Vulkan SPIR-V"
            )
        raise OpenGLRefusal(
            f"OpenGL GLSL cannot place sampler '{name}' at texture binding "
            f"{binding}: binding reaches or exceeds "
            f"gl_MaxCombinedTextureImageUnits ({limit}); use a binding below "
            f"{limit}, or target Vulkan SPIR-V"
        )
