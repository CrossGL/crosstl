"""The binary16 and bfloat16 results of GLSL built-ins that combine several narrow operands.

GLSL output holds such values in ``float`` storage. ``dot``, ``mix`` or ``normalize`` of them computes in binary32, so the
result is rounded before any further use, as the results of operators and of unary built-ins are. ``min``, ``max``,
``clamp``, ``step`` and ``faceforward`` return one of their operands or a small constant, which needs no rounding.
"""

from __future__ import annotations

from ..semantics.half_matrices import matrix_shape

__all__ = ["narrow_float_builtin_result"]

_SCALAR_RESULTS = frozenset({"determinant", "distance", "dot", "length"})
_OPERAND_RESULTS = frozenset(
    {
        "atan",
        "cross",
        "mix",
        "mod",
        "normalize",
        "pow",
        "reflect",
        "refract",
        "smoothstep",
    }
)


def narrow_float_builtin_result(codegen, name, arguments):
    """The narrow type of ``name(arguments)``, or ``None`` when the call computes no narrow value."""
    if name not in _SCALAR_RESULTS and name not in _OPERAND_RESULTS:
        return None
    if name in codegen.function_return_types or not arguments:
        return None
    types = [codegen.glsl_source_expression_type(argument) for argument in arguments]
    if name == "determinant":
        return "half" if matrix_shape(str(types[0] or "")) else None
    halves = [codegen.glsl_half_width(value) for value in types]
    if all(halves):
        family, widths = "half", halves
    else:
        family = "bfloat"
        widths = [codegen.glsl_bfloat_width(value) for value in types]
        if not all(widths):
            return None
    width = 1 if name in _SCALAR_RESULTS else max(widths)
    if width == 1:
        return "half" if family == "half" else "bfloat16_t"
    return f"{family}{width}"
