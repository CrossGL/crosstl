"""Slang's ``static`` variables of a function, which keep their value from one call to the next."""

from ..common_ast import AssignmentNode, VariableNode

__all__ = ["is_static_local"]


def is_static_local(statement) -> bool:
    """Whether ``statement`` declares a ``static`` variable that the function may write."""
    if isinstance(statement, AssignmentNode):
        statement = statement.left
    if not isinstance(statement, VariableNode) or not statement.vtype:
        return False
    qualifiers = {str(item).lower() for item in statement.qualifiers or []}
    return "static" in qualifiers and "const" not in qualifiers
