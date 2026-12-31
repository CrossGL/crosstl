"""``x op= y`` and ``x = y`` on a structure that defines the operator itself.

The preprocessor writes an ``operator op=`` as a helper (:mod:`.member_operators`, :mod:`.concrete_free_operators`).
One that takes its operand by value updates a copy of ``x`` and returns it, so ``x = helper(x, y)`` stores what the
operator stores, in ``device`` and ``threadgroup`` memory too. One that takes a reference works on ``x`` itself, since
``x += x`` lets its body read what it wrote: ``helper(x, y)``.

``x = y`` runs an ``operator=`` only where one takes ``y`` ([over.ass]). A value of the structure's own type is copied
member by member when no operator takes it, and a declaration ``S x = y`` is no assignment.
"""

from __future__ import annotations

from .aggregate_scalar_conversions import refuse_structure_operator
from .free_operator_names import ASSIGNMENT_OPERATORS
from .implicit_constructor_conversions import (
    MetalAssignmentOperatorError,
    converting_constructor_value,
)
from .MetalAst import (
    ArrayAccessNode,
    InitializerListNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["structure_operator_assignment"]


def structure_operator_assignment(codegen, node, is_main):
    """``x op= y`` or ``x = y`` through the operator that the structure of ``x`` defines, or ``None``."""
    operator = getattr(node, "operator", None)
    if operator not in ASSIGNMENT_OPERATORS:
        return None
    plain = operator == "="
    if plain and (
        not codegen.metal_free_operator_candidates("=", 2)
        or (isinstance(node.left, VariableNode) and getattr(node.left, "vtype", None))
    ):
        return None
    target_type = codegen.expression_metal_type(node.left)
    if (
        target_type is None
        or codegen.metal_pointer_pointee_type_once(target_type) is not None
        or codegen.normalized_metal_type(codegen.resolve_type_alias(target_type))
        not in codegen.struct_member_types
    ):
        return None
    location = getattr(node, "source_location", None)
    if plain and not _assigns_through_an_operator(codegen, target_type, node, is_main):
        return None
    selected = None
    if codegen.metal_repeatable_lvalue(node.left):
        selected = codegen.resolve_metal_free_operator(
            operator, (node.left, node.right), location
        )
    in_place = selected is not None and codegen.reference_parameter(selected.params[0])
    if selected is None or (in_place and not _is_thread_object(codegen, node.left)):
        refuse_structure_operator(codegen, operator, (node.left,), location)
        return None
    call = codegen.generate_metal_free_operator_call(
        operator, (node.left, node.right), is_main, location
    )
    if in_place:
        return call
    return f"{codegen.generate_expression(node.left, is_main)} = {call}"


def _assigns_through_an_operator(codegen, target_type, node, is_main):
    """Whether ``x = y`` runs an ``operator=`` of the structure, not the copy that every structure has."""
    identity = codegen.metal_source_overload_type_identity
    target = identity(target_type)
    operands = [
        identity(_value_type(codegen, function.params[1]))
        for function in codegen.metal_free_operator_candidates("=", 2)
        if identity(_value_type(codegen, function.params[0])) == target
    ]
    if not operands:
        return False
    value = node.right
    if isinstance(value, InitializerListNode):
        raise MetalAssignmentOperatorError(
            target_type, "braced list", getattr(node, "source_location", None)
        )
    value_type = codegen.metal_source_overload_value_type(
        codegen.expression_metal_type(value)
    )
    if value_type is not None and identity(value_type) == target:
        return target in operands
    if value_type is None:
        return False
    # A value that no ``operator=`` takes becomes the structure first, through its converting constructor.
    from .MetalCrossGLCodeGen import MetalSourceOverloadResolutionError

    try:
        codegen.resolve_metal_free_operator("=", (node.left, value))
    except MetalSourceOverloadResolutionError:
        if converting_constructor_value(codegen, target_type, value, is_main) is None:
            raise
        return False
    return True


def _value_type(codegen, parameter):
    parameter_type = codegen.metal_source_overload_parameter_type(parameter)
    return codegen.reference_element_type(parameter_type) or parameter_type


def _is_thread_object(codegen, expression):
    """Whether ``expression`` names an object that a ``thread S&`` parameter can bind."""
    while isinstance(expression, (MemberAccessNode, ArrayAccessNode)):
        expression = (
            expression.object
            if isinstance(expression, MemberAccessNode)
            else expression.array
        )
    if isinstance(expression, UnaryOpNode) and expression.op == "*":
        expression = expression.operand
    if not isinstance(expression, VariableNode):
        return False
    declared = str(codegen.current_variable_types.get(expression.name) or "").split()
    qualifiers = set(codegen.current_variable_type_qualifiers.get(expression.name, ()))
    return not (qualifiers | set(declared)) & {
        "device",
        "constant",
        "threadgroup",
        "volatile",
    }
