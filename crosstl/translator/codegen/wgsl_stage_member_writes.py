"""Writes to part of a matrix or array member that WGSL output splits into one field per element.

A WGSL stage input or output holds scalars and vectors only (WGSL section 13.3.1.3), so ``mat3 m`` is the fields
``m_0``, ``m_1`` and ``m_2``. A constant column names its field, ``output.m_1 = v``. A column or an element that a run-time
index selects has no field to name, so a write to it goes through a copy::

    {
        var output_m: mat3x3<f32> = mat3x3<f32>(output.m_0, output.m_1, output.m_2);
        output_m[i].x = v;
        output.m_0 = output_m[0];
        ...
    }
"""

from __future__ import annotations

import copy

from ..ast import ArrayAccessNode, AssignmentNode, IdentifierNode
from .wgsl_whole_stage_members import whole_stage_array, whole_stage_array_assignment

__all__ = [
    "constant_stage_matrix_column",
    "wgsl_stage_member_write",
    "writes_stage_member_element",
]

_PARENTS = ("vector_expr", "object_expr", "array_expr")


def constant_stage_matrix_column(generator, expr):
    """The field that holds ``o.m[1]`` for a split matrix member and a constant index, else ``None``."""
    access = generator.stage_interface_matrix_access(expr.array_expr)
    if access is None:
        return None
    index = generator.resolve_integer_expression(expr.index_expr)
    if index is None or not 0 <= index < access["columns"]:
        return None
    return generator.stage_interface_matrix_access_field(access, index)


def writes_stage_member_element(generator, target):
    """Whether ``target`` is a split array member, or is or is part of what a run-time index selects from one."""
    if isinstance(target, ArrayAccessNode):
        if generator.stage_interface_array_access(target) is not None:
            return generator.resolve_integer_expression(target.index_expr) is None
    if whole_stage_array(generator, target) is not None:
        return True
    return _run_time_element(generator, target)[0] is not None


def wgsl_stage_member_write(generator, node, indent):
    """The statements of an assignment to a split array, or through a run-time index into one, else ``None``."""
    whole = whole_stage_array_assignment(generator, node, indent)
    if whole is not None:
        return whole
    link, fields = _run_time_element(generator, node.target)
    if link is None:
        return None
    member = link.array_expr
    generator.require_repeatable_matrix_operands(
        "assignment to a split stage-interface member", (member.object_expr,)
    )
    outer, pad = "    " * indent, "    " * (indent + 1)
    member_type = generator.expression_type(member)
    whole = generator.type_name_string(member_type)
    values = ", ".join(fields)
    generator.push_identifier_scope()
    try:
        name = generator.declare_synthetic_local_identifier(
            f"{generator.swizzle_base_name(generator.generate_expression(member.object_expr))}"
            f"_{member.member}"
        )
        generator.register_value_type(name, member_type)
        generator.register_local_mutability(name, True)
        lines = [f"{outer}{{", f"{pad}var {name}: {whole} = {whole}({values});"]
        target = _replace(node.target, member, IdentifierNode(name))
        write = AssignmentNode(target, node.value, node.operator)
        lines.append(generator.generate_assignment_statement(write, indent + 1))
        lines += [f"{pad}{field} = {name}[{i}];" for i, field in enumerate(fields)]
    finally:
        generator.pop_identifier_scope()
    return "\n".join([*lines, f"{outer}}}"])


def _run_time_element(generator, target):
    """``(o.m[i], fields)`` for the split member that ``target`` writes at a run-time index, else ``(None, None)``."""
    node = target
    while node is not None:
        if (
            isinstance(node, ArrayAccessNode)
            and generator.resolve_integer_expression(node.index_expr) is None
        ):
            matrix = generator.stage_interface_matrix_access(node.array_expr)
            if matrix is not None:
                field = generator.stage_interface_matrix_access_field
                return node, [field(matrix, i) for i in range(matrix["columns"])]
            array = generator.stage_interface_array_access(node)
            if array is not None and node is not target:
                field = generator.stage_interface_array_access_field
                return node, [field(array, i) for i in range(array["size"])]
        node = next(
            (getattr(node, name) for name in _PARENTS if getattr(node, name, None)),
            None,
        )
    return None, None


def _replace(node, old, new):
    """A copy of the target ``node`` with its part ``old`` replaced by ``new``."""
    if node is old:
        return new
    name = next(name for name in _PARENTS if getattr(node, name, None) is not None)
    copied = copy.copy(node)
    setattr(copied, name, _replace(getattr(node, name), old, new))
    return copied
