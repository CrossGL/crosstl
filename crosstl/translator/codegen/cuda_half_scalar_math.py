"""CUDA and HIP output: CrossGL math built-ins on scalar ``half`` values.

``cuda_fp16.h`` and ``hip_fp16.h`` declare ``__half`` with conversions to and from ``float`` and with the arithmetic
operators, but the C math functions (``sqrtf``, ``fabsf``, ``fmaxf``, ``isnan`` ...) take ``float`` or ``double``
only. A call ``sqrtf(h)`` of a half ``h`` converts it and returns ``float``, so ``h + sqrtf(h)`` has a ``__half``
and a ``float`` operand, for which both headers declare several ``operator+`` and nvcc and hipcc report an
ambiguous call; ``fmax(h, h)`` and ``isnan(h)`` are ambiguous between the ``float`` and ``double`` overloads.

CrossGL math on ``f16`` returns ``f16`` (computed in binary32 and rounded once, :mod:`crosstl.translator.semantics.
half`), so the generators write a call whose operands are all scalar halves as the ``float`` function of the widened
operands, narrowed again: ``__float2half(sqrtf(__half2float(h)))``. Rounding a binary32 result of ``+ - * /`` or
``sqrt`` to binary16 equals rounding the exact result once, because binary32 has more than ``2 * 11 + 2``
significand bits, and the exact functions (``abs``, ``floor``, ``fmax`` ...) return a binary16 value already.
``fma`` is the one operation where the widened form would round twice, so it is ``__hfma``, which both headers
declare and which rounds once. ``isnan``, ``isinf`` and ``isfinite`` return ``bool`` and are not narrowed.

A call with a ``float``, ``double``, vector or unknown operand is left to the generator's other rules.
"""

from __future__ import annotations

__all__ = ["generate_scalar_half_math_call"]

# CrossGL built-in -> the CUDA and HIP float function of the same value.
_FLOAT_FUNCTIONS = {
    "sqrt": "sqrtf",
    "inversesqrt": "rsqrtf",
    "inverseSqrt": "rsqrtf",
    "rsqrt": "rsqrtf",
    "pow": "powf",
    "sin": "sinf",
    "cos": "cosf",
    "tan": "tanf",
    "asin": "asinf",
    "acos": "acosf",
    "atan": "atanf",
    "atan2": "atan2f",
    "sinh": "sinhf",
    "cosh": "coshf",
    "tanh": "tanhf",
    "asinh": "asinhf",
    "acosh": "acoshf",
    "atanh": "atanhf",
    "exp": "expf",
    "exp2": "exp2f",
    "exp10": "exp10f",
    "log": "logf",
    "log2": "log2f",
    "log10": "log10f",
    "abs": "fabsf",
    "fabs": "fabsf",
    "floor": "floorf",
    "ceil": "ceilf",
    "trunc": "truncf",
    "round": "roundf",
    "roundEven": "rintf",
    "rint": "rintf",
    "min": "fminf",
    "max": "fmaxf",
    "fmin": "fminf",
    "fmax": "fmaxf",
    "fmod": "fmodf",
    "copysign": "copysignf",
}
_PREDICATES = {"isnan": "isnan", "isinf": "isinf", "isfinite": "isfinite"}
_ARITY = {
    **{name: 1 for name in _FLOAT_FUNCTIONS},
    **{name: 1 for name in _PREDICATES},
    "pow": 2,
    "atan2": 2,
    "min": 2,
    "max": 2,
    "fmin": 2,
    "fmax": 2,
    "fmod": 2,
    "copysign": 2,
    "fma": 3,
    "mad": 3,
}
# ``atan(y, x)`` is CrossGL's two-operand arc tangent.
_TWO_OPERAND_SPELLINGS = {"atan": "atan2f"}


def _scalar_half(generator, raw_arg) -> bool:
    arg_type = generator.expression_result_type(raw_arg)
    if arg_type is None:
        return False
    if (
        generator.vector_type_info(arg_type) is not None
        or generator.native_vector_component_type(arg_type) is not None
    ):
        return False
    return generator.map_vector_arithmetic_type(arg_type) in {"half", "__half"}


def generate_scalar_half_math_call(generator, func_name, raw_args, args):
    """The CUDA or HIP text of a math built-in on scalar halves, or ``None`` when another rule writes the call."""
    if not isinstance(func_name, str) or len(raw_args) != len(args) or not args:
        return None
    if generator.is_user_defined_function(func_name):
        return None
    if func_name in _TWO_OPERAND_SPELLINGS and len(args) == 2:
        float_function = _TWO_OPERAND_SPELLINGS[func_name]
    elif _ARITY.get(func_name) == len(args):
        float_function = _FLOAT_FUNCTIONS.get(func_name)
    else:
        return None
    if not all(_scalar_half(generator, raw_arg) for raw_arg in raw_args):
        return None
    if func_name in {"fma", "mad"}:
        return f"__hfma({', '.join(args)})"
    widened = ", ".join(f"__half2float({arg})" for arg in args)
    if func_name in _PREDICATES:
        return f"{_PREDICATES[func_name]}({widened})"
    return f"__float2half({float_function}({widened}))"
