"""CUDA and HIP output: CrossGL math built-ins on the native ``half2``.

``vector_type_info`` leaves the native ``half2`` (``half2``, ``f16vec2``, ``vec2<f16>``) undescribed so that its
arithmetic stays native, so ``abs``, ``min``, ``clamp`` and the other built-ins below reached the scalar rules and
were written as the ``float`` functions of the whole vector: ``fabsf(a)``, ``fminf(a, b)``, ``fmaf(a, b, c)``. nvcc
rejects those, as it has no conversion from ``__half2`` to ``float``. ``sign`` and ``step`` were written as one ``?:``
over the vector, which hipcc accepts but evaluates with HIP's ``operator<(const __half2&, const __half2&)``, a single
``bool`` that is true only when both lanes compare true, so both lanes got the same result.

The generators write these calls through ``__device__`` helpers that compute each lane in ``float`` and build the
result with ``__floats2half2_rn``, as the ``cgl_half2_*`` helpers of ``sin`` or ``pow`` do. The lanes are read with
``__low2float`` and ``__high2float``: HIP's ``amd_hip_fp16.h`` (ROCm 5.7) declares ``__half2``'s ``x`` and ``y`` as
``unsigned short`` bit patterns, which ``__half2float`` would convert as numbers (#4474). A scalar operand next to the
vector applies to both lanes, as GLSL's ``genType`` functions with a ``float`` parameter do. ``fma`` of three
``half2`` values is ``__hfma2``, which both headers declare and which rounds each lane once.

``mix`` with a ``half2`` weight is left to the native arithmetic, which compiles. A call with any other vector
operand is left to the generator's other rules.
"""

from __future__ import annotations

from .cuda_half_scalar_math import generate_scalar_half_math_call

__all__ = ["generate_half_math_call", "half2_math_result_type"]

# CrossGL built-in -> the parameter names of its helper, in GLSL's order.
_PARAMETERS = {
    "abs": ("x",),
    "sign": ("x",),
    "fract": ("x",),
    "frac": ("x",),
    "min": ("x", "y"),
    "max": ("x", "y"),
    "clamp": ("x", "minVal", "maxVal"),
    "step": ("edge", "x"),
    "atan": ("y", "x"),
    "atan2": ("y", "x"),
    "smoothstep": ("edge0", "edge1", "x"),
    "mix": ("x", "y", "a"),
    "lerp": ("x", "y", "a"),
}
# Each name above -> the one its helper is named after.
_CANONICAL = {
    **{name: name for name in _PARAMETERS},
    "frac": "fract",
    "lerp": "mix",
    "atan2": "atan",
}
_FUSED = {"fma", "mad"}


def _lane_expression(generator, func_name, lanes):
    """The ``float`` value of one lane of ``func_name`` applied to ``lanes``."""
    if func_name == "abs":
        return f"fabsf({lanes[0]})"
    if func_name == "sign":
        x = lanes[0]
        return f"(({x}) > 0.0f ? 1.0f : (({x}) < 0.0f ? -1.0f : 0.0f))"
    if func_name in {"fract", "frac"}:
        return f"({lanes[0]} - floorf({lanes[0]}))"
    if func_name == "min":
        return f"fminf({lanes[0]}, {lanes[1]})"
    if func_name == "max":
        return f"fmaxf({lanes[0]}, {lanes[1]})"
    if func_name == "clamp":
        return f"fminf(fmaxf({lanes[0]}, {lanes[1]}), {lanes[2]})"
    if func_name == "step":
        return f"(({lanes[1]}) < ({lanes[0]}) ? 0.0f : 1.0f)"
    if func_name in {"atan", "atan2"}:
        return f"atan2f({lanes[0]}, {lanes[1]})"
    if func_name == "smoothstep":
        return f"{generator.require_smoothstep_helper('float')}({', '.join(lanes)})"
    # mix and lerp
    return f"({lanes[0]} + ({lanes[1]} - {lanes[0]}) * {lanes[2]})"


def _operand_shape(generator, raw_arg):
    """``"v"`` for a native half2, ``"h"`` for a scalar half, ``"f"`` for another scalar, ``None`` otherwise."""
    arg_type = generator.expression_result_type(raw_arg)
    if generator.native_vector_component_type(arg_type) == "half":
        return "v"
    if arg_type is None or generator.vector_type_info(arg_type) is not None:
        return None
    scalar = generator.scalar_component_type(arg_type)
    if scalar is not None and scalar not in {"half", "float", "double", "int", "uint"}:
        return None
    if generator.map_vector_arithmetic_type(arg_type) in {
        "half",
        "__half",
    }:
        return "h"
    return "f"


def _shapes(generator, func_name, raw_args, args):
    """The operand shapes of a call this module writes, or ``None``."""
    if not isinstance(func_name, str) or len(raw_args or []) != len(args or []):
        return None
    if func_name in _FUSED:
        arity = 3
    else:
        parameters = _PARAMETERS.get(func_name)
        if parameters is None:
            return None
        arity = len(parameters)
    if len(raw_args) != arity or generator.is_user_defined_function(func_name):
        return None
    shapes = [_operand_shape(generator, raw_arg) for raw_arg in raw_args]
    if None in shapes or "v" not in shapes:
        return None
    if func_name in _FUSED and shapes != ["v", "v", "v"]:
        return None
    if func_name in {"mix", "lerp"} and shapes[2] == "v":
        return None
    return shapes


def half2_math_result_type(generator, func_name, raw_args):
    """``half2`` for a call this module writes, else ``None``."""
    if _shapes(generator, func_name, raw_args, raw_args) is None:
        return None
    return "half2"


def generate_half2_math_call(generator, func_name, raw_args, args):
    """The CUDA or HIP text of a math built-in on a native ``half2``, or ``None`` when another rule writes it."""
    shapes = _shapes(generator, func_name, raw_args, args)
    if shapes is None:
        return None
    if func_name in _FUSED:
        return f"__hfma2({', '.join(args)})"
    canonical = _CANONICAL[func_name]
    suffix = "" if all(shape == "v" for shape in shapes) else "_" + "".join(shapes)
    helper_name = f"cgl_half2_{canonical}{suffix}"
    if helper_name not in generator.helper_functions:
        names = _PARAMETERS[canonical]
        parameter_types = {"v": "half2", "h": "__half", "f": "float"}
        parameters = ", ".join(
            f"{parameter_types[shape]} {name}" for name, shape in zip(names, shapes)
        )
        lanes = []
        for lane_read in ("__low2float", "__high2float"):
            operands = [
                (
                    f"{lane_read}({name})"
                    if shape == "v"
                    else f"__half2float({name})" if shape == "h" else name
                )
                for name, shape in zip(names, shapes)
            ]
            lanes.append(_lane_expression(generator, canonical, operands))
        generator.helper_functions[helper_name] = (
            f"__device__ inline half2 {helper_name}({parameters})\n"
            "{\n"
            f"    return __floats2half2_rn({lanes[0]}, {lanes[1]});\n"
            "}"
        )
    return f"{helper_name}({', '.join(args)})"


def generate_half_math_call(generator, func_name, raw_args, args):
    """The CUDA or HIP text of a math built-in on a scalar ``half`` or a native ``half2``, or ``None``."""
    call = generate_scalar_half_math_call(generator, func_name, raw_args, args)
    if call is not None:
        return call
    return generate_half2_math_call(generator, func_name, raw_args, args)
