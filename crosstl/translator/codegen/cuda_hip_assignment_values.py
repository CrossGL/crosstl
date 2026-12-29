"""Assignments that take several C++ statements where one expression has to stand, for CUDA and HIP.

``v.yx = e`` has no single C++ assignment, because CUDA and HIP vectors have no swizzles. As a statement it is
written as one assignment per component. Where an expression is needed, such as ``(v.yx = e).x`` or the update of a
``for`` loop, :func:`swizzle_assignment_value` puts those statements in a lambda that is called at once and returns
the components that were written:

    [&]() { int2 t = e; v.y = t.x; v.x = t.y; return make_int2(v.y, v.x); }()

The same lambda writes an assignment that names its target more than once, because C++ has no operator for it, when the
target has a side effect, as in ``b[i++] += v`` for a vector ``b[i]``, or when the value changes what the target
reads: see :func:`assignment_with_target_once`.

An index in the target is evaluated once, into a local, because the target is written and then read back. A target
behind a pointer that moves, as in ``(*p++).yx = e``, is bound to a reference for the same reason. The value,
the index and the old components of a compound assignment are evaluated in the order of the source language (see
:mod:`crosstl.translator.semantics.assignment_order`); C++ leaves the order of the arguments of a helper open.
"""

from __future__ import annotations

from ..ast import AssignmentNode, BinaryOpNode, IdentifierNode, MemberAccessNode
from ..semantics.assignment_order import VALUE_WRITES_TARGET, WHOLE_SWIZZLE
from ..semantics.compound_values import identifier_names
from ..semantics.lower import COMPOUND_TARGET_READ
from ..semantics.rewrite import (
    child_slot_list,
    clone,
    get_child,
    set_child,
)
from ..semantics.value_effects import index_names
from .c_reference_parameters import output_argument_root
from .cuda_hip_output_copies import unused_local_name, with_fixed_indices
from .cuda_subscripts import is_matrix_product

__all__ = ["assignment_with_target_once", "swizzle_assignment_value"]

_IN_STEPS = "cgl_assignment_in_steps"


def swizzle_assignment_value(codegen, node):
    """The text of the assignment ``node`` as one expression, or ``None`` when its target is not a swizzle."""
    if not _is_swizzle(codegen, node.target):
        return None
    return _assignment_in_steps(codegen, node)


def assignment_with_target_once(codegen, node):
    """The text of an assignment that evaluates its target once and in the order of the source language, or ``None``
    when the ordinary text already does."""
    if node.annotations.get(_IN_STEPS):
        return None
    named_again = _names_target_again(codegen, node)
    if named_again and not codegen.value_effects.repeatable(node.target):
        return _assignment_in_steps(codegen, node)
    # C++17 evaluates the value of ``target = value`` before the target, as DXC does.
    if not (named_again or codegen.assignment_order.target_first):
        return None
    names = index_names(node.target)
    # A compound assignment also reads the target itself.
    if _old_value_path(node.value) is not None or (
        node.operator != "=" and (named_again or _reads_first(codegen, node.target))
    ):
        names.add(output_argument_root(node.target))
    if node.annotations.get(VALUE_WRITES_TARGET) or codegen.value_effects.can_change(
        node.value, names
    ):
        return _assignment_in_steps(codegen, node)
    return None


def _is_swizzle(codegen, target):
    return len(codegen.member_swizzle_components(target) or ()) > 1


def _reads_first(codegen, target):
    """Whether a compound assignment to ``target`` reads the old value before it evaluates the operand."""
    order = codegen.assignment_order
    return order.read_first or (
        order.swizzle_read_first
        and (
            _is_swizzle(codegen, target) or bool(target.annotations.get(WHOLE_SWIZZLE))
        )
    )


def _names_target_again(codegen, node):
    """Whether the output of ``node`` names its target more than once: C++ has no operator for it."""
    if _is_swizzle(codegen, node.target):
        return True
    if node.operator == "=":
        # An integer compound assignment arrives as ``target = helper(target, value)``.
        return _old_value_path(node.value) is not None
    target_type = codegen.expression_result_type(node.target)
    if codegen.vector_type_info(target_type) is not None:
        return True
    if is_matrix_product(codegen, node.value, node.operator):
        return True
    if node.operator == "%=":
        return any(
            codegen.is_floating_value_type(operand_type)
            for operand_type in (
                target_type,
                codegen.expression_result_type(node.value),
            )
        )
    # A multiply intrinsic carries a precise product, as ``x = f(x, y)``.
    return (
        node.operator == "*="
        and bool(codegen.PRECISE_MULTIPLY_INTRINSICS)
        and bool(codegen.current_precise_evaluation)
    )


def _assignment_in_steps(codegen, node):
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
        target = _in_a_reference(codegen, node.target, indices)
    value, operator = node.value, node.operator
    # An integer compound assignment arrives as ``target = helper(target, value)``.
    path = _old_value_path(value)
    if (path is not None or operator != "=") and not codegen.value_effects.repeatable(
        value
    ):
        old = target
        reads_first = _reads_first(codegen, node.target)
        if reads_first:
            old = _local(codegen, "cgl_old", target, reads)
        if path is not None:
            # Indices that are evaluated after the value may change what its operands read.
            changing = None if order.target_first or not indices else node.target
            value = _with_operands_in_locals(codegen, value, old, values, changing)
        else:
            value = _local(codegen, "cgl_assigned", value, values)
            if reads_first:
                value, operator = BinaryOpNode(old, operator[:-1], value), "="
    elif indices and not order.target_first:
        value = _local(codegen, "cgl_assigned", value, values)
    statements = (
        [*indices, *reads, *values] if order.target_first else [*values, *indices]
    )
    assignment = AssignmentNode(target, value, operator)
    assignment.annotations[_IN_STEPS] = True
    statements.append(codegen.format_assignment_expression(assignment))
    return statements, target


def _in_a_reference(codegen, target, statements):
    """``target`` through a new reference to it, or to the vector of a swizzle, for a pointer that moves."""
    swizzle = _is_swizzle(codegen, target)
    referenced = target.object_expr if swizzle else target
    name = unused_local_name(codegen, "cgl_vector")
    statements.append(f"auto&& {name} = {codegen.visit(referenced)}")
    codegen.register_variable_type(name, codegen.expression_result_type(referenced))
    reference = IdentifierNode(name)
    return MemberAccessNode(reference, target.member) if swizzle else reference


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


def _with_operands_in_locals(codegen, value, old, statements, changing=None):
    """``value`` with ``old`` for the old value of the target, and in locals the operands with side effects and
    those that the target ``changing`` can change."""
    effects = codegen.value_effects
    value = current = clone(value)
    for slot in _old_value_path(value):
        for other in child_slot_list(current):
            operand = get_child(current, *other)
            if other != slot and (
                not effects.repeatable(operand)
                or (
                    changing is not None
                    and effects.can_change(changing, identifier_names(operand))
                )
            ):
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
