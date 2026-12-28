"""Lists that initialize an array of subgroup matrices, as assignments to its elements.

A Metal class fills its results with one of them::

    simdgroup_matrix<T, 8, 8> results[TM * TN] = {simdgroup_matrix<T, 8, 8>(0)};

No target has a list of such matrices: they are declared first and filled one by one. The elements that the list leaves
out are zero.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions

__all__ = ["assign_matrix_lists"]


def assign_matrix_lists(program) -> int:
    """Replace the lists of matrices in ``program`` by assignments; returns how many there were."""
    if not isinstance(program, A.ShaderNode):
        return 0
    return sum(_rewrite(function.body) for function in iter_functions(program))


def _rewrite(body):
    if not isinstance(body, A.ASTNode):
        return 0
    changed = 0
    for node in list(body.walk()):
        statements = getattr(node, "statements", None)
        if not isinstance(statements, list):
            continue
        result = []
        for statement in statements:
            result.append(statement)
            if _is_matrix_list(statement):
                changed += 1
                result += _assignments(statement)
        statements[:] = result
    return changed


def _is_matrix_list(node):
    return (
        isinstance(node, A.VariableNode)
        and isinstance(node.var_type, A.ArrayType)
        and isinstance(node.var_type.element_type, A.CooperativeMatrixType)
        and isinstance(node.initial_value, A.ArrayLiteralNode)
    )


def _assignments(declaration):
    matrix, size = declaration.var_type.element_type, declaration.var_type.size
    given = list(declaration.initial_value.elements)
    for name, held in list(vars(declaration).items()):
        if held is declaration.initial_value:
            setattr(declaration, name, None)
    declaration.qualifiers = [q for q in declaration.qualifiers or [] if q != "const"]
    declaration.is_mutable = True
    statements = [
        _assigned(declaration.name, _number(index), value, matrix)
        for index, value in enumerate(given)
    ]
    if not isinstance(size, A.ExpressionNode):
        size = _number(size) if isinstance(size, int) else size
    if size is None or getattr(size, "value", None) == len(given):
        return statements
    zero = A.CooperativeMatrixOpNode("diagonal", [_zero(matrix)], matrix)
    index = f"{declaration.name}_index"
    counter = A.VariableNode(
        index, A.PrimitiveType("int"), initial_value=_number(len(given))
    )
    condition = A.BinaryOpNode(A.IdentifierNode(index), "<", size)
    update = A.UnaryOpNode("++", A.IdentifierNode(index))
    fill = _assigned(declaration.name, A.IdentifierNode(index), zero, matrix)
    return [*statements, A.ForNode(counter, condition, update, A.BlockNode([fill]))]


def _assigned(name, index, value, matrix):
    if isinstance(value, A.CooperativeMatrixOpNode) and value.result_type is None:
        value.result_type = value.expression_type = matrix
    place = A.ArrayAccessNode(A.IdentifierNode(name), index)
    return A.ExpressionStatementNode(A.AssignmentNode(place, value))


def _zero(matrix):
    element = matrix.element_type
    return A.FunctionCallNode(A.IdentifierNode(element.name), [_number(0)])


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))
