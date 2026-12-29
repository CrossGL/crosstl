"""Metal's ``interpolant<T, P>``: fragment inputs that the shader interpolates itself.

:mod:`..semantics.pulled_inputs` marks the members of the ``[[stage_in]]`` structure that a program interpolates and names
the reads of them. A member carries no interpolation attribute then: the type says whether the value is
perspective-correct, and each read where in the pixel it is taken (MSL specification, "Interpolation Functions").

Metal counts the offset of ``interpolate_at_offset`` from the upper left corner of the pixel. GLSL and HLSL count from its
center, which lies half a pixel further along both axes.
"""

from __future__ import annotations

from ..ast import AssignmentNode, TernaryOpNode
from ..semantics.pulled_inputs import PULLS

__all__ = ["interpolant_declaration", "interpolant_read", "interpolant_read_type"]


def interpolant_declaration(member, declaration):
    """``declaration``, the text of a structure member, with the type that ``member`` has as an interpolant."""
    mode = getattr(member, "interpolant", None)
    if mode is None:
        return declaration
    kind, rest = declaration.strip().split(" ", 1)
    return f"    interpolant<{kind}, interpolation::{mode}> {rest}\n"


def interpolant_read(codegen, expr, func_name):
    """The method call for a read of an interpolant, or ``None`` for another call."""
    if func_name not in PULLS:
        return None
    place, *others = expr.arguments
    arguments = [codegen.generate_expression(argument) for argument in others]
    if func_name == "cgl_pull_at_offset":
        offset = arguments[0]
        if isinstance(others[0], (AssignmentNode, TernaryOpNode)):
            offset = f"({offset})"
        arguments = [f"{offset} + 0.5"]
    method = func_name.replace("cgl_pull_", "interpolate_")
    return f"{codegen.generate_expression(place)}.{method}({', '.join(arguments)})"


def interpolant_read_type(codegen, expr, func_name):
    """The type of the value that a read of an interpolant gives, or ``None`` for another call."""
    if func_name not in PULLS:
        return None
    return codegen.type_name_string(expr.expression_type)
