"""Swizzle assignments whose value is used, for CUDA and HIP.

``v.yx = e`` has no single C++ assignment, because CUDA and HIP vectors have no swizzles. As a statement it is
written as one assignment per component. Where an expression is needed, such as ``(v.yx = e).x`` or the update of a
``for`` loop, :func:`swizzle_assignment_value` puts those statements in a lambda that is called at once and returns
the components that were written:

    [&]() { int2 t = e; v.y = t.x; v.x = t.y; return make_int2(v.y, v.x); }()
"""

from __future__ import annotations

from ..ast import AssignmentNode
from .cuda_hip_output_copies import with_fixed_indices

__all__ = ["swizzle_assignment_value"]


def swizzle_assignment_value(codegen, node):
    """The text of the assignment ``node`` as one expression, or ``None`` when its target is not a swizzle."""
    if len(codegen.member_swizzle_components(node.target) or ()) < 2:
        return None
    saved_types = dict(codegen.variable_types)
    statements = []
    try:
        # The target is written and then read back, so its indices are evaluated once, before both.
        target = with_fixed_indices(codegen, node.target, statements)
        if target is None:
            target = node.target
        assignment = AssignmentNode(target, node.value, node.operator)
        statements.append(codegen.format_assignment_expression(assignment))
        statements.append(f"return {codegen.visit(target)}")
    finally:
        codegen.variable_types.clear()
        codegen.variable_types.update(saved_types)
    return f"[&]() {{ {' '.join(f'{statement};' for statement in statements)} }}()"
