"""OpenCL C spellings of CrossGL's built-in values and functions.

CrossGL names its built-ins as GLSL does. OpenCL C 3.0 has most of GLSL's common, geometric and exponential
functions under the same names (sections 6.15.2 to 6.15.5), and its work-item functions (section 6.15.1) return the
compute built-in values. The exceptions are spelled here:

- GLSL's ``fract(x)`` is ``x - floor(x)`` and ``mod(x, y)`` is ``x - y * floor(x / y)`` (GLSL 4.60 section 8.3);
  OpenCL C's ``fract`` clamps below 1 and takes a pointer, and its ``fmod`` truncates, so both are CrossGL helpers.
  So are ``reflect``, ``refract`` and ``faceforward``, which OpenCL C lacks.
- OpenCL C's integer ``abs`` returns the unsigned type (section 6.15.3), so a signed ``abs`` converts back, and
  ``popcount`` keeps its operand's type where GLSL's ``bitCount`` returns ``int`` lanes.
- A GLSL function of a vector and a scalar applies the scalar to every lane; the scalar is widened to the vector
  first, which every OpenCL C overload accepts.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..semantics.hub_types import HubType, type_from_name
from ..semantics.opencl_intrinsics import (
    DATA_FUNCTIONS,
    DEFAULT_ATOMICS,
    ENQUEUE_FUNCTIONS,
    EVENT_FUNCTIONS,
    OPENCL_COMPARISONS,
    OPENCL_FUNCTIONS,
    OPENCL_MATH,
    PACKED_DOTS,
    PIPE_FUNCTIONS,
    POINTER_FUNCTIONS,
    VECTOR_MEMORY,
    WORK_ITEM_QUERIES,
)
from .opencl_barriers import DEVICE_BARRIERS, device_barrier
from .opencl_data_functions import lower_data_call
from .opencl_enqueue import lower_enqueue
from .opencl_extended_bits import BIT_FUNCTIONS, lower_bit_call
from .opencl_float_atomics import FLOAT_WORD_ATOMICS, float_atomic
from .opencl_integer_dot import integer_dot, is_byte_vector
from .opencl_math import lower_math
from .opencl_ordered_atomics import lower_default_atomic, lower_fence
from .opencl_pipes import lower_pipe_function
from .opencl_pointer_functions import lower_event_function, lower_pointer_function
from .opencl_printf import lower_print
from .opencl_refusals import refuse
from .opencl_types import (
    BOOL,
    INT,
    QUEUE,
    SIZE_T,
    UINT,
    CLType,
    scalar_name,
    spell,
    value,
)
from .opencl_vector_memory import lower_vector_memory

__all__ = [
    "SUBGROUP_MASKS",
    "WORK_ITEM_VALUES",
    "common_type",
    "convert",
    "lower_builtin_call",
    "BUILTIN_FUNCTIONS",
]

# Each cl_khr_subgroup_ballot mask is one uint4, unlike work-item IDs queried one dimension at a time.
SUBGROUP_MASKS = {
    f"gl_Subgroup{op}Mask": (f"get_sub_group_{op.lower()}_mask", 4)
    for op in ("Eq", "Ge", "Gt", "Le", "Lt")
}
# Compute built-in values: the work-item function and number of uint lanes.
WORK_ITEM_VALUES = {
    "gl_GlobalInvocationID": ("get_global_id", 3),
    "gl_LocalInvocationID": ("get_local_id", 3),
    "gl_WorkGroupID": ("get_group_id", 3),
    "gl_NumWorkGroups": ("get_num_groups", 3),
    "gl_WorkGroupSize": ("get_local_size", 3),
    "gl_LocalInvocationIndex": ("get_local_linear_id", 1),
    "gl_SubgroupSize": ("get_max_sub_group_size", 1),
    "gl_SubgroupInvocationID": ("get_sub_group_local_id", 1),
    "gl_NumSubgroups": ("get_num_sub_groups", 1),
    "gl_SubgroupID": ("get_sub_group_id", 1),
    **SUBGROUP_MASKS,
}
_SUBGROUP_VALUES = frozenset(
    {
        "gl_SubgroupSize",
        "gl_SubgroupInvocationID",
        "gl_NumSubgroups",
        "gl_SubgroupID",
        *SUBGROUP_MASKS,
    }
)

# Floating-point functions of one operand with OpenCL C's name and GLSL's meaning (result: the operand's type).
_FLOAT_UNARY = {
    name: name
    for name in (
        "sin cos tan asin acos sinh cosh tanh asinh acosh atanh exp exp2 log log2 sqrt floor ceil trunc round "
        "radians degrees normalize exp10 log10 logb cbrt expm1 log1p erf erfc lgamma tgamma sinpi cospi tanpi asinpi acospi atanpi rint"
    ).split()
}
_FLOAT_UNARY.update(
    {
        "inverseSqrt": "rsqrt",
        "inversesqrt": "rsqrt",
        "rsqrt": "rsqrt",
        "roundEven": "rint",
    }
)
# Floating-point functions of several operands of one type (result: that type).
_FLOAT_NARY = {
    "pow": ("pow", 2),
    "atan2": ("atan2", 2),
    "atan2pi": ("atan2pi", 2),
    "powr": ("powr", 2),
    "fmod": ("fmod", 2),
    "mix": ("mix", 3),
    "lerp": ("mix", 3),
    "step": ("step", 2),
    "smoothstep": ("smoothstep", 3),
    "fma": ("fma", 3),
    "mad": ("mad", 3),
    "fmin": ("fmin", 2),
    "fmax": ("fmax", 2),
    "fdim": ("fdim", 2),
    "hypot": ("hypot", 2),
    "nextafter": ("nextafter", 2),
    "copysign": ("copysign", 2),
    "remainder": ("remainder", 2),
}
# GLSL's vector relations, which give a ``bool`` per component.
_VECTOR_RELATIONS = {
    "lessThan": "<",
    "lessThanEqual": "<=",
    "greaterThan": ">",
    "greaterThanEqual": ">=",
    "equal": "==",
    "notEqual": "!=",
}
# Functions of integer or floating-point operands of one type.
_GENERIC_NARY = {"min": ("min", 2), "max": ("max", 2), "clamp": ("clamp", 3)}
# MSL 3.2 section 6.13 and OpenCL C 3.0 section 6.15.3 define these at the operand width in each lane.
# In particular, clz and ctz return the width for zero, and abs_diff always returns unsigned lanes.
_INTEGER_BUILTINS = {
    "clz": ("clz", 1),
    "ctz": ("ctz", 1),
    "hadd": ("hadd", 2),
    "rhadd": ("rhadd", 2),
    "rotate": ("rotate", 2),
    "mul24": ("mul24", 2),
    "mad24": ("mad24", 3),
    "absdiff": ("abs_diff", 2),
    "addsat": ("add_sat", 2),
    "subsat": ("sub_sat", 2),
    "mulhi": ("mul_hi", 2),
    "madhi": ("mad_hi", 3),
    "madsat": ("mad_sat", 3),
}
# Bit reinterpretations: the CrossGL name, the element type of the result.
_BITCASTS = {
    "floatBitsToInt": INT,
    "floatBitsToUint": UINT,
    "intBitsToFloat": value("f", 32),
    "uintBitsToFloat": value("f", 32),
    "asint": INT,
    "asuint": UINT,
    "asfloat": value("f", 32),
    "asint16": value("i", 16),
    "asuint16": value("u", 16),
    "asfloat16": value("f", 16),
    "doubleBitsToLong": value("i", 64),
    "longBitsToDouble": value("f", 64),
}
_BIT_CAST = re.compile(r"(?:as_type|bitcast)<(.+)>")
_ATOMICS = {
    "atomicAdd": ("atomic_add", 1),
    "atomicSub": ("atomic_sub", 1),
    "atomicMin": ("atomic_min", 1),
    "atomicMax": ("atomic_max", 1),
    "atomicAnd": ("atomic_and", 1),
    "atomicOr": ("atomic_or", 1),
    "atomicXor": ("atomic_xor", 1),
    "atomicExchange": ("atomic_xchg", 1),
    "atomicCompSwap": ("atomic_cmpxchg", 2),
}
# OpenCL C exchanges ``float`` values (section 6.15.12.7.1 of OpenCL C 1.2); :mod:`.opencl_float_atomics` has the rest.
_FLOAT_ATOMICS = frozenset({"atomicExchange", "atomicStore"})
_COMPARE_EXCHANGES = frozenset(
    {
        "atomicCompareExchange",
        "atomicCompareExchangeWeak",
        "atomicCompareExchangeStrong",
    }
)
# Barriers and memory fences (OpenCL C 3.0 section 6.15.8 and 6.15.9).
_BARRIERS = {
    "barrier": "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)",
    "groupMemoryBarrier": "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)",
    "memoryBarrierShared": "mem_fence(CLK_LOCAL_MEM_FENCE)",
    "memoryBarrier": "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)",
    "memoryBarrierBuffer": "mem_fence(CLK_GLOBAL_MEM_FENCE)",
    "workgroupBarrier": "barrier(CLK_LOCAL_MEM_FENCE)",
    "subgroupBarrier": (
        "sub_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE | CLK_IMAGE_MEM_FENCE, memory_scope_sub_group)"
    ),
    "storageBarrier": "barrier(CLK_GLOBAL_MEM_FENCE)",
    "GroupMemoryBarrierWithGroupSync": "barrier(CLK_LOCAL_MEM_FENCE)",
    "GroupMemoryBarrier": "mem_fence(CLK_LOCAL_MEM_FENCE)",
    "workgroupExecutionBarrier": "work_group_barrier(0)",
}
BUILTIN_FUNCTIONS = frozenset(
    {
        *OPENCL_FUNCTIONS,
        *BIT_FUNCTIONS,
        *_FLOAT_UNARY,
        *_FLOAT_NARY,
        *_GENERIC_NARY,
        *_BITCASTS,
        *_INTEGER_BUILTINS,
        *_ATOMICS,
        *_BARRIERS,
        *DEVICE_BARRIERS,
        *_COMPARE_EXCHANGES,
        "atomicLoad",
        "atomicStore",
        "buffer_load",
        "buffer_store",
        "abs",
        "sign",
        "mod",
        "saturate",
        "atan",
        "length",
        "distance",
        "dot",
        "cross",
        "reflect",
        "refract",
        "faceforward",
        *_VECTOR_RELATIONS,
        "any",
        "all",
        "not",
        "ilogb",
        "isnan",
        "isinf",
        "isfinite",
        "bitCount",
        "ldexp",
    }
)
_KIND_RANK = {"b": 0, "i": 1, "u": 2, "f": 3}


def common_type(types, floating=False) -> CLType:
    """The type GLSL's implicit conversions give operands of ``types``: the widest kind and lane count."""
    values = [t for t in types if t is not None and t.is_value]
    if len(values) != len([t for t in types if t is not None]) or not values:
        refuse("function: an operand is not a scalar or vector value")
    lanes = max(t.lanes for t in values)
    if any(t.lanes not in (1, lanes) for t in values):
        refuse("function: operands have different vector sizes")
    kind = max((t.value.kind for t in values), key=_KIND_RANK.get)
    if floating and kind != "f":
        kind = "f"
    bits = (
        max(t.value.bits for t in values if t.value.kind == kind)
        if any(t.value.kind == kind for t in values)
        else 32
    )
    if kind == "b":
        bits = 1
    elif kind == "u":
        # ``long`` holds every ``uint`` and every ``uchar``: the wider integer decides, unsigned only on a tie.
        widest = max(t.value.bits for t in values if t.value.kind in "iu")
        if widest > bits:
            kind, bits = "i", widest
        elif (
            bits == 64
            and lanes == 1
            and all(t.value.bits <= 32 or t == SIZE_T for t in values)
        ):
            # Arithmetic on size_t and narrower integers keeps the device width.
            return SIZE_T
    return CLType("value", HubType(kind, bits, lanes))


def convert(text: str, source: CLType, target: CLType) -> str:
    """``text`` (of type ``source``) converted to ``target`` as GLSL's constructors and implicit conversions do."""
    if source == target:
        return text
    if (
        (target.kind == "event" or target == QUEUE)
        and source.is_scalar
        and source.is_integer
        and re.fullmatch(r"0[ulUL]*", text)
    ):
        return "0"
    if not (source.is_value and target.is_value):
        refuse(
            f"conversion: a {source.kind} value does not convert to a {target.kind} value in OpenCL C"
        )
    if target.is_scalar:
        if source.is_vector:
            refuse("conversion: a vector does not convert to a scalar")
        if target.is_bool:
            return f"(({text}) != 0)"
        return f"(({spell(target)})({text}))"
    if source.is_scalar:
        if target.is_bool:
            return f"(({spell(target)})({convert(text, source, BOOL)} ? -1 : 0))"
        element = target.scalar()
        return f"(({spell(target)})({convert(text, source, element)}))"
    if source.lanes != target.lanes:
        refuse(
            f"conversion: a {source.lanes}-lane vector does not convert to {target.lanes} lanes"
        )
    if target.is_bool:
        zero = (
            "0"
            if source.value.bits == 32 and source.value.kind == "i"
            else f"({scalar_name(source)})0"
        )
        return mask(f"({text} != {zero})", source)
    if source.is_bool:
        # -1 for true: the negated lane is 1.
        text = f"-({text})"
        if target.value == HubType("i", 32, target.lanes):
            return f"({text})"
    return f"convert_{spell(target)}({text})"


def mask(text: str, compared: CLType) -> str:
    """A vector comparison of ``compared`` operands, whose integer lanes have their width, as a ``bvec``."""
    if compared.is_bool or compared.value.bits == 32:
        return text
    return f"convert_int{compared.lanes}({text})"


def _float_operand(text, t):
    if not t.is_value:
        refuse("function: a floating-point function takes a scalar or vector")
    target = common_type([t], floating=True)
    return convert(text, t, target), target


def _bit_cast(gen, name, arguments):
    """The bits of the only argument as the type ``name``, which has the same size (section 6.4.4.2)."""
    named = type_from_name(name)
    if named is None or named.kind == "b" or len(arguments) != 1:
        refuse(f"function: a bit cast to '{name}' has no OpenCL C form")
    result = CLType("value", named)
    text, source = gen.expression(arguments[0])
    if (
        not source.is_value
        or source.is_bool
        or source.value.bits * source.lanes != named.bits * named.lanes
    ):
        refuse(f"function: a bit cast to {spell(result)} takes a value of its size")
    return f"as_{spell(result)}({text})", result


def lower_builtin_call(gen, name, arguments):
    """The OpenCL C text and type of a call of the CrossGL built-in ``name``, or ``None`` when it is not one.

    ``arguments`` holds the argument nodes; ``gen`` renders them and keeps the helpers a lowering needs.
    """
    if name in {"printf", "debugPrintfEXT", "opencl_printf"}:
        return lower_print(gen, name, arguments)
    cast = _BIT_CAST.fullmatch(name)
    if cast is not None:
        return _bit_cast(gen, cast[1], arguments)
    if name in DATA_FUNCTIONS:
        return lower_data_call(gen, name, arguments)
    if name in EVENT_FUNCTIONS or name == "event_t":
        return lower_event_function(gen, name, arguments)
    if name in ENQUEUE_FUNCTIONS:
        return lower_enqueue(gen, name, arguments)
    if name in PIPE_FUNCTIONS:
        return lower_pipe_function(gen, name, arguments)
    if name in POINTER_FUNCTIONS:
        return lower_pointer_function(gen, name, arguments)
    if name in VECTOR_MEMORY:
        return lower_vector_memory(gen, name, arguments)
    if name in DEVICE_BARRIERS:
        if arguments:
            refuse(f"function: {name} takes no arguments")
        return device_barrier(name, gen.read_write_images), CLType("void")
    if name in OPENCL_MATH and not (name == "fract" and len(arguments) == 1):
        return lower_math(gen, name, arguments)
    if name not in BUILTIN_FUNCTIONS:
        return None
    if name == "opencl_atomic_work_item_fence":
        return lower_fence(gen, arguments)
    if name in _BARRIERS:
        if arguments:
            refuse(f"function: {name} takes no arguments")
        return _BARRIERS[name], CLType("void")
    if name.startswith("opencl_") and name[7:] in DEFAULT_ATOMICS:
        return lower_default_atomic(gen, name, arguments)
    if name in _ATOMICS:
        return _atomic(gen, name, arguments)
    if name in ("atomicLoad", "atomicStore"):
        return _atomic_access(gen, name, arguments)
    if name in _COMPARE_EXCHANGES:
        return _compare_exchange(gen, name, arguments)
    if name in ("buffer_load", "buffer_store"):
        return _buffer_access(gen, name, arguments)
    rendered = [gen.expression(argument) for argument in arguments]
    texts = [text for text, _ in rendered]
    types = [t for _, t in rendered]
    count = len(arguments)

    def arity(expected):
        if count != expected:
            refuse(f"function: {name} takes {expected} arguments, not {count}")

    if name in BIT_FUNCTIONS:
        return lower_bit_call(gen, name, texts, types)
    if name in WORK_ITEM_QUERIES:
        arity(WORK_ITEM_QUERIES[name])
        if types and not (types[0].is_scalar and types[0].is_integer):
            refuse(f"function: {name} takes a scalar integer dimension")
        result = UINT if name == "get_work_dim" else SIZE_T
        return f"{name}({', '.join(texts)})", result
    if name == "atan":
        if count == 2:
            return _nary(gen, "atan2", texts, types, floating=True)
        arity(1)
        text, t = _float_operand(texts[0], types[0])
        return f"atan({text})", t
    if name in _FLOAT_UNARY:
        arity(1)
        text, t = _float_operand(texts[0], types[0])
        return f"{_FLOAT_UNARY[name]}({text})", t
    if name in _FLOAT_NARY:
        cl, expected = _FLOAT_NARY[name]
        arity(expected)
        if name in ("mix", "lerp") and types[2].is_bool:
            return _select(texts, types)
        return _nary(gen, cl, texts, types, floating=True)
    if name in _GENERIC_NARY:
        cl, expected = _GENERIC_NARY[name]
        arity(expected)
        return _nary(gen, cl, texts, types, floating=False)
    if name in _INTEGER_BUILTINS:
        cl, expected = _INTEGER_BUILTINS[name]
        arity(expected)
        t = types[0]
        if not t.is_integer or any(other != t for other in types[1:]):
            refuse(f"function: {name} requires integer operands of the same type")
        if name in ("mul24", "mad24") and t.value.bits != 32:
            refuse(f"function: {name} takes 32-bit integer operands")
        if name == "absdiff":
            t = value("u", t.value.bits, t.lanes)
        return f"{cl}({', '.join(texts)})", t
    if name in _BITCASTS:
        arity(1)
        source = types[0]
        result = _BITCASTS[name].with_lanes(source.lanes)
        bits = result.value.bits
        if not source.is_value or source.value.bits != bits or source.is_bool:
            refuse(f"function: {name} takes {bits}-bit operands")
        return f"as_{spell(result)}({texts[0]})", result
    if name == "abs":
        arity(1)
        t = types[0]
        if not t.is_value or t.is_bool:
            refuse("function: abs takes a numeric operand")
        if t.is_float:
            return f"fabs({texts[0]})", t
        if t.value.kind == "u":
            return texts[0], t
        unsigned = CLType("value", HubType("u", t.value.bits, t.lanes))
        return convert(f"abs({texts[0]})", unsigned, t), t
    if name == "sign":
        arity(1)
        t = types[0]
        if t.is_float:
            return f"sign({texts[0]})", t
        if not t.is_integer or t.value.kind != "i":
            refuse("function: sign takes a signed or floating-point operand")
        one = convert("1", INT, t)
        minus = convert("-1", INT, t)
        return f"clamp({texts[0]}, {minus}, {one})", t
    if name in ("fract", "mod", "reflect", "refract", "faceforward"):
        return _helper_call(gen, name, texts, types)
    if name == "saturate":
        arity(1)
        text, t = _float_operand(texts[0], types[0])
        zero, one = convert("0.0f", value("f", 32), t), convert(
            "1.0f", value("f", 32), t
        )
        return f"clamp({text}, {zero}, {one})", t
    if (
        name in PACKED_DOTS
        or name == "dot_acc_sat"
        or (name == "dot" and count == 2 and all(map(is_byte_vector, types)))
    ):
        return integer_dot(gen, name, texts, types)
    if name in ("length", "distance", "dot"):
        arity(1 if name == "length" else 2)
        text, t = _nary(gen, name, texts, types, floating=True)
        return text, t.scalar()
    if name == "cross":
        arity(2)
        text, t = _nary(gen, "cross", texts, types, floating=True)
        # OpenCL C also defines cross(float4, float4), with a zero fourth component.
        if t.lanes not in (3, 4) or (
            t.lanes == 4 and any(source != t for source in types)
        ):
            refuse("function: cross takes matching 3- or 4-lane vectors")
        return text, t
    if name in OPENCL_COMPARISONS:
        arity(2)
        t = types[0]
        if not t.is_float or t != types[1]:
            refuse(f"function: {name} takes matching floating-point operands")
        # The scalar overload returns 0 or 1. Each vector lane is zero or all bits set.
        result = value("i", t.value.bits, t.lanes) if t.is_vector else INT
        return f"{name}({texts[0]}, {texts[1]})", result
    if name in ("bitselect", "select"):
        arity(3)
        return _masked_selection(name, texts, types)
    if name in ("any", "all", "not"):
        arity(1)
        t = types[0]
        if name != "not" and t.is_integer and t.value.kind == "i":
            # Scalar any/all are deprecated in OpenCL C 3.0. Read the same sign bit.
            if t.is_scalar:
                return f"({texts[0]} < 0)", INT
            return f"{name}({texts[0]})", INT
        if not t.is_bool:
            kind = "bool" if name == "not" else "bool or signed integer"
            refuse(f"function: {name} takes a {kind} operand")
        if name == "not":
            return f"(!{texts[0]})", t
        return (f"({name}({texts[0]}) != 0)" if t.is_vector else texts[0]), BOOL
    if name in _VECTOR_RELATIONS:
        arity(2)
        t = common_type(types)
        left, right = (convert(text, source, t) for text, source in zip(texts, types))
        text = f"({left} {_VECTOR_RELATIONS[name]} {right})"
        return (mask(text, t) if t.is_vector else text), BOOL.with_lanes(t.lanes)
    if name == "ilogb":
        arity(1)
        text, t = _float_operand(texts[0], types[0])
        return f"ilogb({text})", INT.with_lanes(t.lanes)
    if name in ("isnan", "isinf", "isfinite"):
        arity(1)
        text, t = _float_operand(texts[0], types[0])
        if t.is_vector:
            return mask(f"{name}({text})", t), BOOL.with_lanes(t.lanes)
        return f"(({name}({text})) != 0)", BOOL
    if name == "bitCount":
        arity(1)
        t = types[0]
        if not t.is_integer:
            refuse("function: bitCount takes an integer operand")
        result = INT.with_lanes(t.lanes)
        return convert(f"popcount({texts[0]})", t, result), result
    if name == "ldexp":
        arity(2)
        text, t = _float_operand(texts[0], types[0])
        exponent = INT.with_lanes(t.lanes)
        if not types[1].is_integer:
            refuse("function: ldexp takes an integer exponent")
        return f"ldexp({text}, {convert(texts[1], types[1], exponent)})", t
    refuse(f"function: {name} has no OpenCL C lowering")


def _buffer_access(gen, name, arguments):
    """``buffer_load(b, i)`` and ``buffer_store(b, i, v)``: the element ``b[i]`` of a kernel buffer."""
    if len(arguments) != (2 if name == "buffer_load" else 3):
        refuse(f"function: {name} with {len(arguments)} arguments")
    element = A.ArrayAccessNode(arguments[0], arguments[1])
    if name == "buffer_load":
        return gen.expression(element)
    text, _t = gen.assignment(A.AssignmentNode(element, arguments[2]))
    return text, CLType("void")


def _masked_selection(name, texts, types):
    """OpenCL C uses a bit mask for bitselect and a component mask for select."""
    a, b, mask_type = types
    if name == "select" and mask_type.is_bool:
        return _select(texts, types, name)
    if not a.is_value or a.is_bool or a != b:
        refuse(f"function: {name} takes two matching numeric values")
    if name == "bitselect":
        if mask_type != a:
            refuse("function: bitselect requires all three operands to match")
    elif not (
        mask_type.is_integer
        and mask_type.lanes == a.lanes
        and mask_type.value.bits == a.value.bits
    ):
        refuse("function: select requires an integer mask of matching width and shape")
    elif mask_type.is_vector:
        # When the shared selection pass could not infer the type, it did not
        # normalize the CrossGL condition. Nonzero lanes mean true. An imported
        # OpenCL select has already made its sign-bit test explicit.
        flags = BOOL.with_lanes(a.lanes)
        condition = convert(texts[2], mask_type, flags)
        return _select([*texts[:2], condition], [a, b, flags], name)
    return f"{name}({', '.join(texts)})", a


def _select(texts, types, name="mix"):
    """Boolean mix and select use the second value in lanes where the condition holds."""
    t = common_type(types[:2])
    selector = types[2]
    if selector.lanes != t.lanes and not (name == "select" and selector.is_scalar):
        refuse(f"function: {name} takes a selector with the components of its operands")
    x, y = (convert(text, source, t) for text, source in zip(texts[:2], types[:2]))
    if t.is_scalar:
        if name == "mix":
            return f"({texts[2]} ? {y} : {x})", t
        # Use the function form to evaluate both alternatives even for scalar conditions.
        width = INT if t.is_bool else value("i", t.value.bits)
        chosen = convert(texts[2], selector, width)
        if t.is_bool:
            return f"(select((int)({x}), (int)({y}), {chosen}) != 0)", BOOL
        return f"select({x}, {y}, {chosen})", t
    chosen = convert(texts[2], selector, BOOL.with_lanes(t.lanes))
    if not t.is_bool and t.value.bits != 32:
        width = {8: "char", 16: "short", 64: "long"}[t.value.bits]
        chosen = f"convert_{width}{t.lanes}({chosen})"
    return f"select({x}, {y}, {chosen})", t


def _nary(gen, cl, texts, types, floating):
    t = common_type(types, floating=floating)
    if t.is_bool:
        refuse(f"function: {cl} takes numeric operands")
    operands = ", ".join(convert(text, source, t) for text, source in zip(texts, types))
    return f"{cl}({operands})", t


def _helper_call(gen, name, texts, types):
    counts = {"fract": 1, "mod": 2, "reflect": 2, "refract": 3, "faceforward": 3}
    if len(texts) != counts[name]:
        refuse(f"function: {name} takes {counts[name]} arguments, not {len(texts)}")
    if name == "refract":
        t = common_type(types[:2], floating=True)
        eta = t.scalar()
        operands = [convert(texts[0], types[0], t), convert(texts[1], types[1], t)]
        if not types[2].is_value or types[2].is_vector:
            refuse("function: refract takes a scalar ratio")
        operands.append(convert(texts[2], types[2], eta))
    else:
        t = common_type(types, floating=True)
        operands = [convert(text, source, t) for text, source in zip(texts, types)]
    helper = gen.require_helper(name, t)
    return f"{helper}({', '.join(operands)})", t


def helper_definition(name, t):
    """The OpenCL C definition of the CrossGL helper ``name`` on operands of type ``t``, and its function name."""
    T = spell(t)
    S = scalar_name(t)
    function = f"cgl_{name}_{T}"
    if name == "fract":
        body = f"{T} {function}({T} x) {{\n    return x - floor(x);\n}}"
    elif name == "mod":
        body = f"{T} {function}({T} x, {T} y) {{\n    return x - y * floor(x / y);\n}}"
    elif name == "reflect":
        body = f"{T} {function}({T} i, {T} n) {{\n    return i - ({S})2 * dot(n, i) * n;\n}}"
    elif name == "refract":
        body = (
            f"{T} {function}({T} i, {T} n, {S} eta) {{\n"
            f"    {S} d = dot(n, i);\n"
            f"    {S} k = ({S})1 - eta * eta * (({S})1 - d * d);\n"
            f"    if (k < ({S})0) {{\n        return ({T})(({S})0);\n    }}\n"
            f"    return eta * i - (eta * d + sqrt(k)) * n;\n}}"
        )
    elif name == "faceforward":
        body = f"{T} {function}({T} n, {T} i, {T} r) {{\n    return dot(r, i) < ({S})0 ? n : -n;\n}}"
    else:
        refuse(f"function: {name} has no OpenCL C helper")
    return function, body


def _device_integer(t, space):
    """Legacy OpenCL C atomics guarantee only workgroup scope."""
    return space == "__global" and t.is_integer and t.value.bits == 32


def _device_pointer(target, t):
    """Use the atomic type at the access, keeping the kernel's buffer declaration unchanged."""
    return f"(volatile __global atomic_{spell(t)}*)&{target}"


def _device_call(operation, pointer, values):
    args = [pointer, *values, "memory_order_relaxed"]
    if operation.startswith("compare_exchange"):
        args.append("memory_order_relaxed")
    args.append("memory_scope_device")
    return f"atomic_{operation}_explicit({', '.join(args)})"


def _device_compare_swap(gen, t):
    """A strong comparison leaves the original value in expected on either outcome."""
    scalar = spell(t)
    name = f"cgl_compare_swap_global_{scalar}"
    # A translated OpenCL C kernel can come back as input with an earlier helper of the same name.
    while (
        name in gen.functions
        or name in gen.entry_names
        or name in gen.structs
        or name in gen.resources
        or gen.lookup(name) is not None
    ):
        name += "_"
    exchange = _device_call(
        "compare_exchange_strong", "object", ["&expected", "desired"]
    )
    return name, "\n".join(
        [
            f"{scalar} {name}(volatile __global atomic_{scalar}* object, {scalar} expected, {scalar} desired) {{",
            f"    {exchange};",
            "    return expected;",
            "}",
        ]
    )


def _atomic(gen, name, arguments):
    """An atomic read-modify-write. HLSL's form stores the old value in a last argument."""
    cl, operands = _ATOMICS[name]
    result = None
    if len(arguments) == operands + 2:
        result, arguments = arguments[-1], arguments[:-1]
    if len(arguments) != operands + 1:
        refuse(f"function: {name} takes {operands + 1} arguments, not {len(arguments)}")
    target, t, space, values = _atomic_operands(gen, name, arguments)
    if _device_integer(t, space):
        pointer = _device_pointer(target, t)
        if name == "atomicCompSwap":
            helper = gen.require_built_helper(
                ("device_compare_swap", spell(t)), lambda: _device_compare_swap(gen, t)
            )
            text = f"{helper}({pointer}, {', '.join(values)})"
        else:
            operation = (
                "exchange"
                if name == "atomicExchange"
                else "fetch_" + cl.removeprefix("atomic_")
            )
            text = _device_call(operation, pointer, values)
    else:
        if t.is_float and name not in _FLOAT_ATOMICS:
            cl = float_atomic(gen, name, space)
        text = f"{_sized(cl, t)}(&{target}, {', '.join(values)})"
    if result is None:
        return text, t
    stored, stored_type, _space = gen.lvalue(result)
    return f"({stored} = {convert(text, t, stored_type)})", CLType("void")


def _sized(function, t):
    """``function`` for ``t``: cl_khr_int64_base_atomics and its companion call the 64-bit ones ``atom_``."""
    return function.replace("atomic_", "atom_") if t.value.bits == 64 else function


def wide_atomic_extensions(code):
    """The extensions that the 64-bit atomic functions in ``code`` need (OpenCL Extension Specification 3 and 4)."""
    if re.search(r"\batom_(add|sub|xchg|cmpxchg)\(", code):
        yield "cl_khr_int64_base_atomics"
    if re.search(r"\batom_(min|max|and|or|xor)\(", code):
        yield "cl_khr_int64_extended_atomics"


def _atomic_operands(gen, name, arguments):
    target, t, space = gen.lvalue(arguments[0])
    if space not in ("__global", "__local"):
        refuse(f"function: {name} of a value outside a buffer or workgroup variable")
    floating = t.is_float and (name in _FLOAT_ATOMICS or name in FLOAT_WORD_ATOMICS)
    bits = (32, 64) if t.is_integer else (32,)
    if not (t.is_scalar and (t.is_integer or floating) and t.value.bits in bits):
        refuse(
            f"function: {name} of a {spell(t) if t.is_value else t.kind} value has no OpenCL C atomic"
        )
    values = []
    for argument in arguments[1:]:
        text, source = gen.expression(argument)
        values.append(convert(text, source, t))
    return target, t, space, values


def _atomic_access(gen, name, arguments):
    """Relaxed loads and stores, using device scope for global 32-bit integer memory."""
    if len(arguments) != (1 if name == "atomicLoad" else 2):
        refuse(f"function: {name} with {len(arguments)} arguments")
    target, t, space, values = _atomic_operands(gen, name, arguments)
    if _device_integer(t, space):
        operation = "store" if name == "atomicStore" else "load"
        text = _device_call(operation, _device_pointer(target, t), values)
        return text, CLType("void") if operation == "store" else t
    if name == "atomicStore":
        return f"{_sized('atomic_xchg', t)}(&{target}, {values[0]})", CLType("void")
    if t.is_float:
        load = float_atomic(gen, name, space)
        return f"{load}(&{target})", t
    # Of the 64-bit functions, more devices have the addition.
    function = "atomic_or" if t.value.bits == 32 else "atom_add"
    return f"{function}(&{target}, {convert('0', INT, t)})", t


def _compare_exchange(gen, name, arguments):
    """``atomicCompareExchange(object, expected, desired)``, which returns the old value or stores it in a fourth
    argument, and Metal's form, which updates ``expected`` and returns whether it exchanged.
    """
    if name == "atomicCompareExchange":
        return _atomic(gen, "atomicCompSwap", arguments)
    if len(arguments) != 3:
        refuse(f"function: {name} with {len(arguments)} arguments")
    target, t, target_space, values = _atomic_operands(
        gen, name, [arguments[0], arguments[2]]
    )
    expected, expected_type, space = gen.lvalue(arguments[1])
    if expected_type != t or space:
        refuse(
            f"function: the expected value of {name} is not a local of the same type"
        )
    if _device_integer(t, target_space):
        # A strong exchange also satisfies a weak exchange, without spurious failures.
        text = _device_call(
            "compare_exchange_strong",
            _device_pointer(target, t),
            [f"&{expected}", values[0]],
        )
        return text, BOOL
    helper = gen.require_built_helper(
        ("compare_exchange", spell(t), "object" + target_space),
        lambda: _compare_exchange_helper(gen, t, target_space),
    )
    return f"{helper}(&{target}, &{expected}, {values[0]})", BOOL


def _compare_exchange_helper(gen, t, space):
    scalar = spell(t)
    exchange, equal = _sized("atomic_cmpxchg", t), "old == *expected"
    if t.is_float:
        exchange = float_atomic(gen, "atomicCompSwap", space)
        equal = "as_int(old) == as_int(*expected)"
    name = f"cgl_compare_exchange_{space.strip('_')}_{scalar}"
    return name, "\n".join(
        [
            f"bool {name}(volatile {space} {scalar}* object, {scalar}* expected, {scalar} desired) {{",
            f"    {scalar} old = {exchange}(object, *expected, desired);",
            f"    bool exchanged = {equal};",
            "    *expected = old;",
            "    return exchanged;",
            "}",
        ]
    )


def work_item_read(name, components, workgroup_size):
    """The OpenCL C text and type of a read of the compute built-in ``name`` (``components`` its swizzle or None)."""
    function, lanes = WORK_ITEM_VALUES[name]
    if name in SUBGROUP_MASKS:
        return f"{function}()", UINT.with_lanes(lanes)
    if lanes == 1:
        if components:
            refuse(f"built-in: {name} is a scalar")
        return f"((uint)({function}()))", UINT
    order = components or "xyz"[:lanes]
    indices = []
    for component in order:
        index = "xyzrgb".find(component) % 3 if component in "xyzrgb" else -1
        if index < 0:
            refuse(f"built-in: {name} has no component {component!r}")
        indices.append(index)
    if name == "gl_WorkGroupSize" and workgroup_size is not None:
        lanes_text = [f"{workgroup_size[index]}u" for index in indices]
    else:
        lanes_text = [f"((uint)({function}({index})))" for index in indices]
    if len(lanes_text) == 1:
        return lanes_text[0], UINT
    t = UINT.with_lanes(len(lanes_text))
    return f"(({spell(t)})({', '.join(lanes_text)}))", t


def needs_subgroups(name):
    return name in _SUBGROUP_VALUES
