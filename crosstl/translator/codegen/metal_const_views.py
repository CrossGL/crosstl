"""Local ``const`` views of writable storage that a program casts back to a writable pointer.

::

    const device float* state = fused ? (device float*)a : (device float*)b + n;
    device float* next = (device float*)state + i * slot;
    next[0] = 0.0f;

The cast gives ``next`` the type that ``a`` and ``b`` have, so the write is defined ([expr.const.cast]/6). Metal output
writes no cast that removes ``const``, because it cannot tell such a view from a read-only buffer.
:func:`widen_const_views` proves the difference on the tree: a local that is never assigned, and whose initializer
points into writable parameters only, is declared without its ``const``. That changes no value and no access.
"""

from __future__ import annotations

from collections import Counter

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    IdentifierNode,
    PointerReinterpretNode,
    PointerType,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from ..semantics.hub_types import iter_functions
from .ast_walk import walk_ast_values

__all__ = ["widen_const_views"]

_READ_ONLY = {"const", "constant", "readonly"}


def widen_const_views(program):
    """Drop the ``const`` of each proven view in ``program``, in place."""
    if program is None:
        return
    for function in iter_functions(program):
        nodes = list(walk_ast_values(getattr(function, "body", None)))
        cast_back = {
            root
            for node in nodes
            if isinstance(node, PointerReinterpretNode) and node.target_type.is_mutable
            for root in _pointer_roots(node.expression, set())
        }
        if cast_back:
            _widen_function(function, nodes, cast_back)


def _widen_function(function, nodes, cast_back):
    locals_ = [node for node in nodes if isinstance(node, VariableNode)]
    parameters = list(getattr(function, "parameters", None) or [])
    declared = Counter(node.name for node in (*parameters, *locals_))
    changed = {
        root
        for node in nodes
        if isinstance(node, (AssignmentNode, UnaryOpNode))
        for root in _changed_names(node)
    }
    writable = {
        parameter.name
        for parameter in parameters
        if declared[parameter.name] == 1
        and _names_writable_storage(parameter, parameter.param_type)
    }
    views = []
    for node in locals_:
        if declared[node.name] != 1 or not isinstance(node.var_type, PointerType):
            continue
        roots = _pointer_roots(getattr(node, "initial_value", None), {None})
        if node.name not in changed and roots <= writable:
            writable.add(node.name)
            views.append((node, roots))
    for node, roots in reversed(views):
        if node.name in cast_back:
            # A view of this view loses its `const` only with it.
            cast_back = cast_back | roots
            node.qualifiers = [
                item for item in node.qualifiers if _spelling(item) != "const"
            ]


def _spelling(qualifier):
    return str(getattr(qualifier, "name", qualifier)).lower()


def _names_writable_storage(declaration, declared_type):
    qualifiers = {_spelling(item) for item in declaration.qualifiers or ()}
    if qualifiers & _READ_ONLY:
        return False
    if isinstance(declared_type, PointerType):
        return declared_type.is_mutable and declared_type.address_space != "constant"
    return getattr(declared_type, "name", None) == "RWStructuredBuffer"


def _pointer_roots(expression, unknown):
    """The names that the pointer ``expression`` can come from, or ``unknown`` where that is not visible."""
    if isinstance(expression, IdentifierNode):
        return {expression.name}
    if isinstance(expression, PointerReinterpretNode):
        if not expression.target_type.is_mutable:
            return unknown
        return _pointer_roots(expression.expression, unknown)
    if isinstance(expression, TernaryOpNode):
        return _pointer_roots(expression.true_expr, unknown) | _pointer_roots(
            expression.false_expr, unknown
        )
    if isinstance(expression, BinaryOpNode) and expression.operator in ("+", "-"):
        # `pointer + offset`; an offset on the left is not looked for.
        return _pointer_roots(expression.left, unknown)
    return unknown


def _changed_names(node):
    if isinstance(node, AssignmentNode):
        target = node.target
    elif node.operator in ("++", "--", "&"):
        target = node.operand
    else:
        return set()
    return {target.name} if isinstance(target, IdentifierNode) else set()
