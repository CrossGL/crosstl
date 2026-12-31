"""Which values of a program are pointers that it compares or subtracts, as the loop of an iterator does.

``p != &values[0] + 4`` and ``end - p`` need the places the pointers are at. Where a target has no pointers, only an
index into one memory can tell these apart, and a generator that reads what ``p`` points at would compare the values.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import (
    function_body_nodes,
    is_null_pointer,
    program_function_nodes,
)
from .memory_places import pointee_type
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = [
    "compare_addresses",
    "compared_values",
    "compares_pointers",
    "is_sum",
    "pointer_names",
]

_COMPARISONS = frozenset({"==", "!=", "<", ">", "<=", ">="})


def is_sum(node):
    """Whether ``node`` is ``a + b`` or ``a - b``."""
    return isinstance(node, A.BinaryOpNode) and node.operator in ("+", "-")


def compared_values(function):
    """The pairs of values that ``function`` compares or subtracts, but for tests of a null pointer."""
    return [
        (node.left, node.right)
        for node in function_body_nodes(function)
        if isinstance(node, A.BinaryOpNode)
        and (node.operator in _COMPARISONS or node.operator == "-")
        and not is_null_pointer(node.left)
        and not is_null_pointer(node.right)
    ]


def pointer_names(function):
    """The names of the parameters and variables of ``function`` that are pointers."""
    names = {
        parameter.name
        for parameter in function.parameters or []
        if pointee_type(parameter, "param_type")
    }
    names.update(
        node.name
        for node in function_body_nodes(function)
        if isinstance(node, A.VariableNode) and pointee_type(node, "var_type")
    )
    return names


def compares_pointers(program) -> bool:
    """Whether a function of ``program`` compares two pointers or subtracts one from another."""
    arrays = None
    for function in program_function_nodes(program):
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        pairs = compared_values(function)
        if not pairs:
            continue
        if arrays is None:
            arrays = {
                node.name
                for node in program.walk()
                if isinstance(node, A.VariableNode)
                and isinstance(node.var_type, A.ArrayType)
            }
        pointers = pointer_names(function)
        named = pointers | arrays
        for left, right in pairs:
            # Two arrays are compared by their values, and ``p - 1`` has a single pointer.
            sides = _is_pointer(left, named), _is_pointer(right, named)
            if all(sides) and (
                _is_pointer(left, pointers) or _is_pointer(right, pointers)
            ):
                return True
    return False


def _is_pointer(node, names):
    if isinstance(node, A.TernaryOpNode):
        return _is_pointer(node.true_expr, names) or _is_pointer(node.false_expr, names)
    if is_sum(node):
        return _is_pointer(node.left, names) != _is_pointer(node.right, names)
    if isinstance(node, A.UnaryOpNode) and node.operator in ("&", "++", "--"):
        return node.operator == "&" or _is_pointer(node.operand, names)
    return isinstance(node, A.IdentifierNode) and node.name in names


def compare_addresses(program) -> None:
    """Compare the indices in ``&values[i] == &values[j]``, for a target that has no pointers."""
    for node in list(program.walk()):
        for field, key in child_slot_list(node):
            compared = get_child(node, field, key)
            if not isinstance(compared, A.BinaryOpNode) or (
                compared.operator not in _COMPARISONS and compared.operator != "-"
            ):
                continue
            left, right = map(_element, (compared.left, compared.right))
            if left and right and _is_same_array(left.array_expr, right.array_expr):
                indices = [call("int", [side.index_expr]) for side in (left, right)]
                written = A.BinaryOpNode(indices[0], compared.operator, indices[1])
                set_child(node, field, key, written)


def _element(node):
    """``values[i]`` of ``&values[i]``, or ``None``."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "&":
        return node.operand if isinstance(node.operand, A.ArrayAccessNode) else None
    return None


def _is_same_array(left, right):
    """Whether ``left`` and ``right`` name one variable or one member of one."""
    if isinstance(left, A.MemberAccessNode) and isinstance(right, A.MemberAccessNode):
        return left.member == right.member and _is_same_array(left.object, right.object)
    return (
        isinstance(left, A.IdentifierNode)
        and isinstance(right, A.IdentifierNode)
        and left.name == right.name
    )
