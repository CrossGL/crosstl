"""HLSL ``f32tof16``, ``f16tof32`` and CrossGL ``infinity()`` in CUDA and HIP output.

HLSL (Shader Model 5) converts each component between ``float`` and the IEEE binary16 bits held in the low 16 bits
of a ``uint``: ``f32tof16(float x)`` returns those bits with the high 16 bits zero, and ``f16tof32(uint x)`` reads
the low 16 bits and ignores the others. Both take and return vectors componentwise. CUDA and HIP have no such
functions, but ``cuda_fp16.h`` and ``hip/hip_fp16.h`` declare the ``__half`` conversions both ways, with round to
nearest even: ``__half_as_ushort(__float2half_rn(x))`` and ``__half2float(__ushort_as_half(u))``. A vector converts
through one ``__device__`` helper per operand type and direction, so its operand is evaluated once.

HLSL converts an operand of another numeric type, an ``int`` or a ``double``, to ``float`` or ``uint`` first, so
each component is converted explicitly. CrossGL's ``infinity()`` is positive infinity, which both spell with the
``INFINITY`` macro of the math headers, the spelling the generators already write for the ``INFINITY`` constant.
"""

from __future__ import annotations

__all__ = [
    "CUDA_HALF_CONVERSION_FUNCTIONS",
    "cuda_half_conversion_result_type",
    "generate_cuda_half_conversion_call",
]

CUDA_HALF_CONVERSION_FUNCTIONS = frozenset({"f32tof16", "f16tof32", "infinity"})

_NUMERIC_COMPONENTS = frozenset({"float", "double", "half", "int", "uint"})
_SCALAR_TYPES = {
    "float": "float",
    "double": "double",
    "half": "half",
    "int": "int",
    "uint": "uint",
    "int32_t": "int",
    "uint32_t": "uint",
    "unsigned int": "uint",
}


def _operand_shape(generator, argument):
    """``(component type, width, vector info or None)`` of an operand, or ``None`` when it is not numeric."""
    type_name = generator.expression_result_type(argument)
    info = generator.vector_type_info(type_name) if type_name else None
    if info is not None:
        if info["component_type"] not in _NUMERIC_COMPONENTS:
            return None
        return info["component_type"], len(info["components"]), info
    component = _SCALAR_TYPES.get(type_name)
    if component is None:
        return None
    return component, 1, None


def cuda_half_conversion_result_type(generator, func_name, raw_args):
    """The result type of a half-conversion or ``infinity()`` call, or ``None`` when it is not one."""
    if func_name not in CUDA_HALF_CONVERSION_FUNCTIONS:
        return None
    if generator.is_user_defined_function(func_name):
        return None
    if func_name == "infinity":
        return "float" if not raw_args else None
    if len(raw_args or []) != 1:
        return None
    shape = _operand_shape(generator, raw_args[0])
    if shape is None:
        return None
    _component, width, _info = shape
    family = "uint" if func_name == "f32tof16" else "float"
    return family if width == 1 else f"{family}{width}"


def generate_cuda_half_conversion_call(
    generator, func_name, raw_args, args, refusal, backend
):
    """The CUDA or HIP for a half-conversion or ``infinity()`` call, or ``None`` for another call.

    ``backend`` is ``"CUDA"`` or ``"HIP"``; ``refusal`` is the backend's typed refusal, raised for a call whose
    arity or operand HLSL would refuse.
    """
    if func_name not in CUDA_HALF_CONVERSION_FUNCTIONS:
        return None
    if generator.is_user_defined_function(func_name):
        return None
    if func_name == "infinity":
        if raw_args:
            raise refusal(
                f"{backend} target supports infinity() with exactly 0 arguments; "
                f"got {len(raw_args)}"
            )
        return "INFINITY"
    if len(raw_args) != 1:
        raise refusal(
            f"{backend} target supports {func_name}() with exactly 1 argument; "
            f"got {len(raw_args)}"
        )
    shape = _operand_shape(generator, raw_args[0])
    if shape is None:
        raise refusal(
            f"{backend} target cannot lower {func_name}() whose operand is not a numeric scalar or vector: "
            f"HLSL {func_name} converts the components of a float or uint scalar or vector"
        )
    component, _width, info = shape
    to_half = func_name == "f32tof16"
    if info is None:
        return _scalar_conversion(to_half, component, args[0])
    helper_name = _require_helper(generator, func_name, to_half, component, info)
    return f"{helper_name}({args[0]})"


def _scalar_conversion(to_half, component, operand):
    if to_half:
        if component != "float":
            operand = f"(float)({operand})"
        return f"(unsigned int)__half_as_ushort(__float2half_rn({operand}))"
    if component != "uint":
        operand = f"(unsigned int)({operand})"
    return f"__half2float(__ushort_as_half((unsigned short)({operand})))"


def _require_helper(generator, func_name, to_half, component, info):
    operand_type = info["type"]
    width = len(info["components"])
    result_family = "uint" if to_half else "float"
    result_type = f"{result_family}{width}"
    helper_name = generator.sanitize_helper_name(f"cgl_{func_name}_{operand_type}")
    if helper_name in generator.helper_functions:
        return helper_name
    components = [
        _scalar_conversion(to_half, component, f"value.{lane}")
        for lane in info["components"]
    ]
    generator.helper_functions[helper_name] = (
        f"__device__ inline {result_type} {helper_name}({operand_type} value)\n"
        "{\n"
        f"    return make_{result_type}({', '.join(components)});\n"
        "}"
    )
    return helper_name
