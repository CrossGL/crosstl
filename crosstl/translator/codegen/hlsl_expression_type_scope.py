"""One type memo for the generation of an HLSL operator or call expression, so that typing it is linear in its size.

``HLSLCodeGen`` asks for the type of an operator expression at every level of the tree it generates:
``generate_hlsl_binary_expression`` types the node it renders (``expression_result_type``,
``hlsl_source_expression_type``), and each of those queries types the node's operands, and theirs, again.
:func:`.type_query_memo.scoped_type_query` shares the answers within one outermost query only, so generating
``c32 + z * (c31 + z * (... c0))`` typed the whole tree once per level: time quadratic in the depth of the expression.
A Horner polynomial of depth 32 took 1.1 s of CPU, and a CUDA sum of 250 terms 13 s.

:func:`expression_type_scope` decorates ``generate_expression``. Generating a binary, unary or ternary operator
or a call opens a scope if needed, and every query that :func:`expression_scoped_type_query` decorates
reuses, until that generation returns, the answer it gave for a node it has already typed. Nothing is kept after it.

The answers are keyed by node and by the variable-type tables in effect, so a query made while a table is swapped (a
callee's parameters in scope) shares nothing with the others. Generating an assignment can change the type the
generator records for the variable it writes (a pointer's element type), so an assignment inside an operator
expression is generated with the scope closed, and the answers kept before it are dropped. The other generator state
those queries read (the struct, function and type tables) does not change while an expression is generated. An entry
keeps its node alive, so a node's ``id`` is never reused for another node while the scope exists, and a query that
raises leaves no entry.
"""

from __future__ import annotations

import functools

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    TernaryOpNode,
    UnaryOpNode,
)

__all__ = ("expression_scoped_type_query", "expression_type_scope")

_SCOPE = "_hlsl_expression_type_scope"
_OPERATOR_NODES = (BinaryOpNode, UnaryOpNode, TernaryOpNode)
_LEAVES = (str, int, float, bool)


def expression_type_scope(generate):
    """Share type queries while generating one operator or call expression."""

    @functools.wraps(generate)
    def generate_expression(self, expr):
        state = self.__dict__
        scope = state.get(_SCOPE)
        if scope is None:
            if type(expr) is not FunctionCallNode and not isinstance(
                expr, _OPERATOR_NODES
            ):
                return generate(self, expr)
            state[_SCOPE] = {}
            try:
                return generate(self, expr)
            finally:
                state[_SCOPE] = None
        if isinstance(expr, AssignmentNode):
            state[_SCOPE] = None
            try:
                return generate(self, expr)
            finally:
                scope.clear()
                state[_SCOPE] = scope
        return generate(self, expr)

    return generate_expression


def expression_scoped_type_query(query):
    """Decorate a one-argument type query so that it reuses its answers within an open expression scope."""
    name = query.__name__

    @functools.wraps(query)
    def scoped(self, expression):
        scope = self.__dict__.get(_SCOPE)
        if scope is None or expression is None or isinstance(expression, _LEAVES):
            return query(self, expression)
        # A temporary callee environment can die and its id can be reused
        # before this expression ends. Keep only the last environment for
        # each query and node, and compare the tables themselves by identity.
        variables = self.__dict__.get("local_variable_types")
        sources = self.__dict__.get("local_variable_source_types")
        # An ordered call may render the same node with temporary arguments
        # before restoring the originals.
        arguments = (
            expression.arguments if type(expression) is FunctionCallNode else None
        )
        slot = (name, id(expression))
        entry = scope.get(slot)
        if (
            entry is not None
            and entry[0] is expression
            and entry[1] is variables
            and entry[2] is sources
            and entry[3] is arguments
        ):
            return entry[4]
        result = query(self, expression)
        scope[slot] = (expression, variables, sources, arguments, result)
        return result

    return scoped
