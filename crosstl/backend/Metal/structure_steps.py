"""``++a`` and ``a++`` for a structure that defines them.

The preprocessor writes the structure's operators as functions (member_operators.py, concrete_free_operators.py). The
one for ``++a`` takes a value and gives it back changed, so the step is ``a = increment(a)``, whose value is that of
``a`` ([over.inc]). The one for ``a++`` changes its argument and returns what the operator's body says.
"""

from __future__ import annotations

from typing import Any

from .aggregate_scalar_conversions import refuse_structure_operator

__all__ = ["render_structure_step"]


def render_structure_step(
    converter: Any, step: Any, is_main: bool, postfix: bool = False
) -> str | None:
    """The CrossGL expression for ``step``, or ``None`` when its operand is no structure of the program."""
    operand = step.operand
    location = getattr(step, "source_location", None)
    operands = (operand, "0") if postfix else (operand,)
    if converter.metal_free_operator_candidates(step.op, len(operands)):
        call = converter.generate_metal_free_operator_call(
            step.op, operands, is_main, location
        )
        if call is not None and postfix:
            return call
        if call is not None and converter.metal_repeatable_lvalue(operand):
            place = converter.generate_with_structured_buffer_lvalue(
                operand, lambda: converter.generate_expression(operand, is_main)
            )
            return f"({place} = {call})"
    refuse_structure_operator(converter, step.op, (operand,), location)
    return None
