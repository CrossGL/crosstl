"""Return the value of a function body's final expression.

A CrossGL function body may end in an expression without a semicolon, as in Rust: ``fn half_of(a: f32) -> f32 { a *
0.5 }`` returns ``a * 0.5``, and an ``if``/``else`` or a ``match`` at the end returns the value its chosen branch ends
in. The emitters of :data:`TARGETS` wrote the expression as a statement whose value is dropped, so the function
returned nothing or a default value. Here it becomes a ``return`` statement before generation. The other emitters write
the ``return`` themselves, and Rust has the same form.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_functions

__all__ = ["TARGETS", "return_tail_values"]

TARGETS = frozenset({"cuda", "hip", "mojo", "opencl", "wgsl"})


def _is_void(type_node):
    return type_node is None or str(getattr(type_node, "name", type_node)) == "void"


def _returned(statement):
    """``statement``, the last one of a body that has a value, with that value returned."""
    if isinstance(statement, A.ExpressionStatementNode):
        if not getattr(statement, "is_tail_expression", False):
            return statement
        result = A.ReturnNode(statement.expression)
        result.source_location = getattr(statement, "source_location", None)
        return result
    if isinstance(statement, A.BlockNode):
        if statement.statements:
            statement.statements[-1] = _returned(statement.statements[-1])
    elif isinstance(statement, A.IfNode):
        for field, alias in (("then_branch", "if_body"), ("else_branch", "else_body")):
            branch = getattr(statement, field, None)
            if branch is None:
                continue
            returned = _returned(branch)
            setattr(statement, field, returned)
            if getattr(statement, alias, None) is branch:
                setattr(statement, alias, returned)
    elif isinstance(statement, A.MatchNode):
        for arm in statement.arms or []:
            arm.body = _returned(arm.body)
    return statement


def return_tail_values(program, target) -> None:
    """Return the final expression of each function that has a result, for the targets that drop it."""
    if target not in TARGETS:
        return
    for function in iter_functions(program):
        body = getattr(function, "body", None)
        if body is None or _is_void(getattr(function, "return_type", None)):
            continue
        if isinstance(body, list):
            if body:
                body[-1] = _returned(body[-1])
        else:
            function.body = _returned(body)
