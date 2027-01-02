"""CrossGL built-in functions written as rust-gpu calls: ``num_traits::Float`` methods, glam methods and spirv_std
functions.

Each CrossGL built-in maps to the Rust function that computes the same thing for the operand types, the pairing the
coverage tables record (``tools/coverage/rust_spellings.py``): ``sqrt(x)`` is ``Float::sqrt``, ``log`` is
``Float::ln``, ``fract`` of a vector is glam's ``fract_gl``, ``min`` of two ``int`` values is spirv_std's
``signed_min``. A vector function glam does not define is applied to each component with glam's ``map``. A built-in
missing here, or one called with operand types it has no Rust form for, returns ``None``, and the generator refuses
the call rather than naming a function rust-gpu does not have.
"""

from __future__ import annotations

from .rust_gpu_common_functions import (
    COMMON_FUNCTION_NAMES,
    generate_common_function_call,
)
from .rust_gpu_math_calls import (
    RUST_GPU_MATH_CALL_NAMES,
    generate_rust_gpu_math_call,
    math_value_call,
    typed_receiver,
)
from .rust_gpu_spelling import glam_vector_prefix
from .rust_vector_types import EXTRA_VECTOR_PREFIXES

_FLOATS = frozenset({"f32", "f64"})
_SIGNED = frozenset({"i32", "i64"})
_UNSIGNED = frozenset({"u32", "u64"})
_VECTOR_SCALARS = {
    "float": "f32",
    "double": "f64",
    "int": "i32",
    "uint": "u32",
    "bool": "bool",
}

# Float methods with one operand that CrossGL spells as the method's name or the name given here.
_FLOAT_UNARY = {
    name: name
    for name in (
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp",
        "exp2",
        "log2",
        "sqrt",
        "abs",
        "floor",
        "ceil",
        "trunc",
        "round",
    )
} | {
    "atan": "atan",
    "log": "ln",
    "degrees": "to_degrees",
    "radians": "to_radians",
    "isnan": "is_nan",
    "isinf": "is_infinite",
}
_FLOAT_BINARY = {"pow": "powf", "atan": "atan2", "min": "min", "max": "max"}
# glam vector methods that compute the CrossGL function component by component, with one operand.
_GLAM_UNARY = {
    "abs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "round": "round",
    "trunc": "trunc",
    "fract": "fract_gl",
    "exp": "exp",
    "exp2": "exp2",
    "log": "ln",
    "log2": "log2",
    "isnan": "is_nan_mask",
    "normalize": "normalize",
    "length": "length",
}
# glam vector methods with a second vector operand.
_GLAM_BINARY = {
    "min": "min",
    "max": "max",
    "dot": "dot",
    "cross": "cross",
    "distance": "distance",
    "reflect": "reflect",
    "equal": "cmpeq",
    "notEqual": "cmpne",
    "lessThan": "cmplt",
    "lessThanEqual": "cmple",
    "greaterThan": "cmpgt",
    "greaterThanEqual": "cmpge",
}
_COMPARISONS = {
    "equal": "==",
    "notEqual": "!=",
    "lessThan": "<",
    "lessThanEqual": "<=",
    "greaterThan": ">",
    "greaterThanEqual": ">=",
}
_CLASSIFICATIONS = frozenset({"isnan", "isinf", "isfinite", "signbit"})
_BIT_FUNCTIONS = frozenset({"bitCount", "bitfieldReverse"})
# The 32-bit number a narrow one computes as.
_WIDENED = {
    "i8": "i32",
    "u8": "u32",
    "i16": "i32",
    "u16": "u32",
    "f16": "f32",
}
_LANE_REDUCTIONS = frozenset({"dot", "length", "distance"})
_INTEGER_VECTOR_METHODS = frozenset({"min", "max", "abs", "equal", "notEqual"}) | {
    "lessThan",
    "lessThanEqual",
    "greaterThan",
    "greaterThanEqual",
}
# spirv_std::arch barriers (crates/spirv-std/src/arch/barrier.rs), with CrossGL's names.
BARRIERS = {
    "barrier": "spirv_std::arch::workgroup_memory_barrier_with_group_sync()",
    "GroupMemoryBarrierWithGroupSync": (
        "spirv_std::arch::workgroup_memory_barrier_with_group_sync()"
    ),
    "memoryBarrierShared": "spirv_std::arch::workgroup_memory_barrier()",
    "GroupMemoryBarrier": "spirv_std::arch::workgroup_memory_barrier()",
    "memoryBarrierBuffer": "spirv_std::arch::device_memory_barrier()",
    "DeviceMemoryBarrier": "spirv_std::arch::device_memory_barrier()",
    "DeviceMemoryBarrierWithGroupSync": (
        "spirv_std::arch::device_memory_barrier_with_group_sync()"
    ),
    "memoryBarrier": "spirv_std::arch::all_memory_barrier()",
    "AllMemoryBarrier": "spirv_std::arch::all_memory_barrier()",
    "AllMemoryBarrierWithGroupSync": (
        "spirv_std::arch::all_memory_barrier_with_group_sync()"
    ),
    "workgroupBarrier": "spirv_std::arch::workgroup_memory_barrier_with_group_sync()",
    "groupMemoryBarrier": "spirv_std::arch::workgroup_memory_barrier()",
    "allMemoryBarrier": "spirv_std::arch::all_memory_barrier()",
    "deviceMemoryBarrier": "spirv_std::arch::device_memory_barrier()",
    # spirv-std has no named function for these two, so they are its OpControlBarrier and OpMemoryBarrier with the
    # operands the SPIR-V output gives them: a workgroup control barrier without memory semantics, and a device-scope
    # acquire-release fence over image memory (GLSL 4.60 section 8.16).
    "workgroupExecutionBarrier": (
        "spirv_std::arch::control_barrier::<"
        "{ spirv_std::memory::Scope::Workgroup as u32 }, "
        "{ spirv_std::memory::Scope::Workgroup as u32 }, "
        "{ spirv_std::memory::Semantics::NONE.bits() }>()"
    ),
    "memoryBarrierImage": (
        "spirv_std::arch::memory_barrier::<"
        "{ spirv_std::memory::Scope::Device as u32 }, "
        "{ spirv_std::memory::Semantics::ACQUIRE_RELEASE.bits() "
        "| spirv_std::memory::Semantics::IMAGE_MEMORY.bits() }>()"
    ),
}

# spirv_std::arch::Derivative methods (crates/spirv-std/src/arch/derivative.rs), implemented for f32 and the f32
# vectors; SPIR-V allows the instructions in fragment shaders only (SPIR-V 1.6 section 3.32.16, OpDPdx).
DERIVATIVES = {
    "dFdx": "dfdx",
    "ddx": "dfdx",
    "dFdxFine": "dfdx_fine",
    "ddx_fine": "dfdx_fine",
    "dFdxCoarse": "dfdx_coarse",
    "ddx_coarse": "dfdx_coarse",
    "dFdy": "dfdy",
    "ddy": "dfdy",
    "dFdyFine": "dfdy_fine",
    "ddy_fine": "dfdy_fine",
    "dFdyCoarse": "dfdy_coarse",
    "ddy_coarse": "dfdy_coarse",
    "fwidth": "fwidth",
    "fwidthFine": "fwidth_fine",
    "fwidth_fine": "fwidth_fine",
    "fwidthCoarse": "fwidth_coarse",
    "fwidth_coarse": "fwidth_coarse",
}
# Calls that end the invocation: discard (GLSL ``discard;`` as a call) is OpKill.
TERMINATORS = {"discard": "spirv_std::arch::kill()"}

RUST_GPU_BUILTIN_NAMES = frozenset(
    set(_FLOAT_UNARY)
    | set(_FLOAT_BINARY)
    | set(_GLAM_UNARY)
    | set(_GLAM_BINARY)
    | set(BARRIERS)
    | set(DERIVATIVES)
    | set(TERMINATORS)
    | COMMON_FUNCTION_NAMES
    | RUST_GPU_MATH_CALL_NAMES
    | {"fma", "clamp", "mix", "any", "all", "not", "inversesqrt"}
)


def _shape(generator, arg):
    """``(scalar, size)`` of an operand: the Rust scalar type and the vector size, 0 for a scalar."""
    type_name = generator.expression_result_type(arg)
    info = generator.vector_type_info(type_name)
    if info is not None:
        return _VECTOR_SCALARS.get(info["component_type"]), info["size"]
    return generator.normalize_scalar_type(type_name), 0


def _operand_shape(generator, arg):
    """:func:`_shape` with the Rust name of every component, also of those glam has no vector of."""
    type_name = generator.expression_result_type(arg)
    info = generator.vector_type_info(type_name)
    if info is not None:
        return generator.normalize_scalar_type(info["component_type"]), info["size"]
    return generator.normalize_scalar_type(type_name), 0


def _method(receiver: str, method: str, *arguments: str) -> str:
    return f"({receiver}).{method}({', '.join(arguments)})"


def generate_rust_gpu_builtin_call(generator, name, args):
    """The rust-gpu spelling of the CrossGL built-in call ``name(args)``, or ``None`` when it has none."""
    if not isinstance(name, str) or name not in RUST_GPU_BUILTIN_NAMES:
        return None
    if generator.is_user_defined_function(name):
        return None
    if name in BARRIERS:
        return BARRIERS[name] if not args else None
    if name in TERMINATORS:
        return TERMINATORS[name] if not args else None
    if name in DERIVATIVES:
        return _derivative_call(generator, name, args)
    if name == "transpose":
        return _transpose_call(generator, args)
    lanewise = _lanewise_call(generator, name, args)
    if lanewise is not None:
        return lanewise
    if name in RUST_GPU_MATH_CALL_NAMES:
        return generate_rust_gpu_math_call(generator, name, args)
    if name == "atan2":
        # HLSL atan2(y, x) is GLSL atan(y, x).
        name = "atan"
    shapes = [_shape(generator, arg) for arg in args]
    if any(scalar is None for scalar, _size in shapes):
        return None
    values = [generator.generate_expression(arg) for arg in args]
    if {("f32", 0), ("f64", 0)} == set(shapes):
        # A literal is an f32 to the generator, whatever the numbers beside it are.
        values = [
            generator.normalize_binary_scalar_operand(arg, value, scalar, "f64")
            for arg, value, (scalar, _size) in zip(args, values, shapes)
        ]
        shapes = [("f64", 0)] * len(shapes)
    if name in COMMON_FUNCTION_NAMES:
        call = generate_common_function_call(name, shapes, values)
        if call is not None:
            return call
    if name == "lerp":
        # HLSL lerp(x, y, s) is GLSL mix(x, y, s).
        name = "mix"
    if all(size == 0 for _scalar, size in shapes):
        return _scalar_call(name, shapes, values)
    return _vector_call(name, shapes, values)


def _lanewise_call(generator, name, args):
    """A call with a vector that glam lacks (:mod:`.rust_vector_types`) or a number narrower than 32 bits.

    It is computed component by component, a narrow component as the 32-bit number of its kind: neither spirv-std's
    functions nor num-traits have forms for narrow ones.
    """
    shapes = [_operand_shape(generator, arg) for arg in args]
    sizes = {size for _scalar, size in shapes if size}
    if len(sizes) > 1 or any(scalar is None for scalar, _size in shapes):
        return None
    size = next(iter(sizes), 0)
    if not any(
        scalar in _WIDENED or (lanes and scalar in EXTRA_VECTOR_PREFIXES)
        for scalar, lanes in shapes
    ):
        return None
    bindings, operands = "", []
    for place, (arg, (scalar, lanes)) in enumerate(zip(args, shapes)):
        kind = _rust_type(scalar, lanes)
        bindings += f"let __v{place}: {kind} = {generator.generate_expression(arg)}; "
        names = [
            f"__v{place}.{lane}" if lanes else f"__v{place}"
            for lane in "xyzw"[: size or 1]
        ]
        if _computed_as(name, scalar) != scalar:
            names = [f"({text} as {_computed_as(name, scalar)})" for text in names]
        operands.append(names)
    result = scalar = _lane_result_scalar(generator, name, args, shapes)
    computed = _computed_as(name, scalar)
    narrow = f" as {scalar}" if computed != scalar else ""
    if name in _LANE_REDUCTIONS:
        value = _lane_reduction(name, computed, list(zip(*operands)))
        return None if value is None else f"{{ {bindings}({value}){narrow} }}"
    scalar_shapes = [(_computed_as(name, kind), 0) for kind, _size in shapes]
    parts = []
    for operand in zip(*operands):
        if name in _COMPARISONS:
            parts.append(f"{operand[0]} {_COMPARISONS[name]} {operand[1]}")
            continue
        part = None
        for form in (math_value_call, generate_common_function_call, _scalar_call):
            part = part or form(name, scalar_shapes, list(operand))
        if part is None:
            return None
        parts.append(part)
    if name in _COMPARISONS or name in _CLASSIFICATIONS:
        result = "bool"
    elif name == "bitCount":
        result = "i32"
    elif narrow:
        parts = [f"({part}){narrow}" for part in parts]
    value = f"{_rust_type(result, size)}::new({', '.join(parts)})" if size else parts[0]
    return f"{{ {bindings}{value} }}"


def _lane_result_scalar(generator, name, args, shapes):
    """Choose the component type of the intrinsic result after promotion."""
    first = next((kind for kind, _ in shapes if kind != "bool"), "bool")
    if first == "f16" and any(kind == "f32" for kind, _ in shapes):
        # A half and a float both compute as f32. Only a half result rounds back
        # to f16, and a selector or exponent need not contribute to the result type.
        value_type = generator.builtin_function_result_type(name, args)
        component = generator.vector_or_scalar_component_type(value_type)
        if generator.normalize_scalar_type(component) == "f32":
            return "f32"
    return first


def _computed_as(name, scalar):
    """The type in which the function ``name`` computes on a ``scalar``."""
    if name in _BIT_FUNCTIONS or scalar not in _WIDENED:
        return scalar
    return _WIDENED[scalar]


def _rust_type(scalar, size):
    return f"{glam_vector_prefix(scalar)}Vec{size}" if size else scalar


def _lane_reduction(name, scalar, lanes):
    """A function of all the components of a vector, or of two, whose lanes ``lanes`` holds."""
    if scalar not in _FLOATS and name != "dot":
        return None
    if name == "distance":
        lanes = [(f"({x} - {y})",) for x, y in lanes]
    value = " + ".join(f"{operand[0]} * {operand[-1]}" for operand in lanes)
    return f"({value})" if name == "dot" else f"({value}).sqrt()"


def _scalar_call(name, shapes, values):
    scalars = {scalar for scalar, _size in shapes}
    if len(scalars) != 1:
        return None
    (scalar,) = scalars
    if scalar == "bool" and name in {"any", "all"} and len(values) == 1:
        return f"({values[0]})"
    receiver = typed_receiver(values[0], scalar)
    if scalar in _FLOATS:
        if len(values) == 1 and name in _FLOAT_UNARY:
            return _method(receiver, _FLOAT_UNARY[name])
        if len(values) == 2 and name in _FLOAT_BINARY:
            return _method(receiver, _FLOAT_BINARY[name], values[1])
        if name == "fma" and len(values) == 3:
            return _method(receiver, "mul_add", values[1], values[2])
        if name == "clamp" and len(values) == 3:
            return _method(receiver, "clamp", values[1], values[2])
        if name == "mix" and len(values) == 3:
            # GLSL defines mix as x * (1 - a) + y * a.
            x, y, a = values
            return f"(({x}) * (1.0 - ({a})) + ({y}) * ({a}))"
        if name == "inversesqrt" and len(values) == 1:
            return f"(1.0 / ({values[0]}).sqrt())"
        # A number is a vector of one component in GLSL's and OpenCL C's geometric functions.
        if name == "length" and len(values) == 1:
            return _method(receiver, "abs")
        if name == "distance" and len(values) == 2:
            return f"(({receiver}) - ({values[1]})).abs()"
        if name == "dot" and len(values) == 2:
            return f"(({receiver}) * ({values[1]}))"
        if name == "normalize" and len(values) == 1:
            return f"{{ let __v = {receiver}; __v / __v.abs() }}"
        return None
    if scalar in _SIGNED | _UNSIGNED and name in {"min", "max"} and len(values) == 2:
        prefix = "signed" if scalar in _SIGNED else "unsigned"
        first, second = values
        if typed_receiver(second, scalar) != second:
            # Of two literals one must say that they are ``u32``.
            first = receiver
        return f"spirv_std::arch::{prefix}_{name}({first}, {second})"
    if scalar in _SIGNED and name == "abs" and len(values) == 1:
        return _method(receiver, "wrapping_abs")
    return None


def _vector_call(name, shapes, values):
    scalars = {scalar for scalar, _size in shapes}
    sizes = {size for _scalar, size in shapes if size}
    if len(sizes) != 1:
        return None
    floating = scalars <= _FLOATS and len(scalars) == 1
    integral = len(scalars) == 1 and scalars <= _SIGNED | _UNSIGNED
    boolean = scalars == {"bool"}
    every_vector = all(size for _scalar, size in shapes)
    if boolean:
        if name in {"any", "all"} and len(values) == 1:
            return _method(values[0], name)
        if name == "not" and len(values) == 1:
            return f"(!({values[0]}))"
        if name in {"equal", "notEqual"} and len(values) == 2 and every_vector:
            # glam compares numeric vectors lane by lane, and boolean ones only as a whole.
            different = f"(({values[0]}) ^ ({values[1]}))"
            return different if name == "notEqual" else f"(!{different})"
        return None
    if integral and name not in _INTEGER_VECTOR_METHODS:
        return None
    if not (floating or integral):
        return None
    if len(values) == 1 and name in _GLAM_UNARY:
        return _method(values[0], _GLAM_UNARY[name])
    if len(values) == 2 and name in _GLAM_BINARY and every_vector:
        return _method(values[0], _GLAM_BINARY[name], values[1])
    if not floating:
        return None
    if name == "isinf" and len(values) == 1:
        # Vec::map returns a float vector, and glam has no infinity mask: a lane is infinite when it is neither
        # finite nor NaN.
        return (
            f"{{ let __v = {values[0]}; !(__v.is_finite_mask() | __v.is_nan_mask()) }}"
        )
    if len(values) == 1 and name in _FLOAT_UNARY:
        return _method(values[0], "map", f"|c| c.{_FLOAT_UNARY[name]}()")
    if name == "pow" and len(values) == 2 and every_vector:
        return _componentwise(shapes[0][0], shapes[0][1], "powf", values)
    if name == "pow" and len(values) == 2 and shapes[0][1] and not shapes[1][1]:
        # glam's powf raises each component to one scalar exponent.
        return _method(values[0], "powf", values[1])
    if name == "atan" and len(values) == 2 and every_vector:
        return _componentwise(shapes[0][0], shapes[0][1], "atan2", values)
    if name == "fma" and len(values) == 3 and every_vector:
        return _method(values[0], "mul_add", values[1], values[2])
    if name == "clamp" and len(values) == 3 and every_vector:
        return _method(values[0], "clamp", values[1], values[2])
    if name == "mix" and len(values) == 3 and every_vector:
        x, y, a = values
        return f"(({x}) * (1.0 - ({a})) + ({y}) * ({a}))"
    if name == "inversesqrt" and len(values) == 1:
        return _method(values[0], "map", "|c| 1.0 / c.sqrt()")
    return None


def _componentwise(scalar, size, method, values):
    """``method`` of the first operand's components with the second's, each operand evaluated once."""
    lanes = "xyzw"[:size]
    first, second = values
    parts = ", ".join(f"__a.{lane}.{method}(__b.{lane})" for lane in lanes)
    prefix = "D" if scalar == "f64" else ""
    return (
        f"{{ let __a = {first}; let __b = {second}; {prefix}Vec{size}::new({parts}) }}"
    )


def _derivative_call(generator, name, args):
    """``Derivative::method(x)`` for an f32 scalar or vector operand, in a function that only fragment shaders run.

    A helper is emitted once for every stage that calls it. SPIR-V has no derivatives in the other stages, so such a
    call in a helper that one of them runs is refused.
    """
    if len(args) != 1 or not generator.rust_gpu_derivatives_allowed():
        return None
    scalar, _size = _shape(generator, args[0])
    if scalar != "f32":
        return None
    value = generator.generate_expression(args[0])
    return f"spirv_std::arch::Derivative::{DERIVATIVES[name]}({value})"


def _transpose_call(generator, args):
    """glam's ``transpose`` of a square matrix, the only matrices rust-gpu's glam has."""
    if (
        len(args) != 1
        or generator.matrix_type_info(generator.expression_result_type(args[0])) is None
    ):
        return None
    return _method(generator.generate_expression(args[0]), "transpose")
