"""Swizzle assignments whose value is used, for CUDA and HIP.

``v.yx = e`` has no single C++ assignment, because CUDA and HIP vectors have no swizzles. As a statement it is
written as one assignment per component. Where an expression is needed, such as ``(v.yx = e).x`` or the update of a
``for`` loop, :func:`swizzle_assignment_value` puts those statements in a lambda that is called at once and returns
the components that were written:

    [&]() { int2 t = e; v.y = t.x; v.x = t.y; return make_int2(v.y, v.x); }()

An index in the target is evaluated once, into a local, because the target is written and then read back. A vector
behind a pointer, as in ``(*p++).yx = e``, is bound to a reference for the same reason. The value,
the index and the old components of a compound assignment are evaluated in the order of the source language (see
:mod:`crosstl.translator.semantics.assignment_order`); C++ leaves the order of the arguments of a helper open.
"""

from __future__ import annotations

from ..ast import AssignmentNode, BinaryOpNode, IdentifierNode, MemberAccessNode
from ..semantics.lower import COMPOUND_TARGET_READ
from ..semantics.rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .cuda_hip_output_copies import unused_local_name, with_fixed_indices

__all__ = ["swizzle_assignment_value"]


def swizzle_assignment_value(codegen, node):
    """The text of the assignment ``node`` as one expression, or ``None`` when its target is not a swizzle."""
    if len(codegen.member_swizzle_components(node.target) or ()) < 2:
        return None
    saved_types = dict(codegen.variable_types)
    try:
        statements, target = _assignment_steps(codegen, node)
        statements.append(f"return {codegen.visit(target)}")
    finally:
        codegen.variable_types.clear()
        codegen.variable_types.update(saved_types)
    return f"[&]() {{ {' '.join(f'{statement};' for statement in statements)} }}()"


def _assignment_steps(codegen, node):
    """The statements that carry out the assignment ``node``, and its target without the indices they evaluate."""
    order = codegen.assignment_order
    indices, reads, values = [], [], []
    target = with_fixed_indices(codegen, node.target, indices)
    if target is None:
        target = _with_vector_in_a_reference(codegen, node.target, indices)
    value, operator = node.value, node.operator
    # An integer compound assignment arrives as ``target = helper(target, value)``.
    path = _old_value_path(value)
    if (path is not None or operator != "=") and not is_pure(value):
        old = target
        if order.swizzle_read_first:
            old = _local(codegen, "cgl_old", target, reads)
        if path is not None:
            value = _with_operands_in_locals(codegen, value, old, values)
        elif order.swizzle_read_first:
            operand = _local(codegen, "cgl_assigned", value, values)
            value, operator = BinaryOpNode(old, operator[:-1], operand), "="
    if indices and not order.target_first and not values:
        value = _local(codegen, "cgl_assigned", value, values)
    statements = (
        [*indices, *reads, *values] if order.target_first else [*values, *indices]
    )
    assignment = AssignmentNode(target, value, operator)
    statements.append(codegen.format_assignment_expression(assignment))
    return statements, target


def _with_vector_in_a_reference(codegen, target, statements):
    """The swizzle ``target`` of a new reference to its vector, which may be written through a pointer that moves."""
    name = unused_local_name(codegen, "cgl_vector")
    vector = target.object_expr
    statements.append(f"auto&& {name} = {codegen.visit(vector)}")
    codegen.register_variable_type(name, codegen.expression_result_type(vector))
    return MemberAccessNode(IdentifierNode(name), target.member)


def _old_value_path(value):
    """The child slots from ``value`` to the old value of the target that it reads, or ``None``."""
    if (getattr(value, "annotations", None) or {}).get(COMPOUND_TARGET_READ):
        return []
    if isinstance(value, AssignmentNode):
        return None
    for slot in child_slot_list(value):
        path = _old_value_path(get_child(value, *slot))
        if path is not None:
            return [slot, *path]
    return None


def _with_operands_in_locals(codegen, value, old, statements):
    """``value`` with ``old`` for the old value of the target, and the operands with side effects in locals."""
    value = current = clone(value)
    for slot in _old_value_path(value):
        for other in child_slot_list(current):
            operand = get_child(current, *other)
            if other != slot and not is_pure(operand):
                set_child(
                    current,
                    *other,
                    _local(codegen, "cgl_assigned", operand, statements),
                )
        parent, current = current, get_child(current, *slot)
        last = slot
    set_child(parent, *last, old)
    return value


def _local(codegen, stem, value, statements):
    """A new local that holds ``value``."""
    name = unused_local_name(codegen, stem)
    statements.append(f"const auto {name} = {codegen.visit(value)}")
    codegen.register_variable_type(name, codegen.expression_result_type(value))
    return IdentifierNode(name)
