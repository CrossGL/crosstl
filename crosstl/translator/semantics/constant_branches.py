"""Branches that a compile-time condition decides, dropped before pointers are lowered.

A template that passes ``nullptr`` for an optional pointer guards its uses with a template argument:

.. code-block:: c

    if (false) ids[i] = i;                               // if (ARG_SORT) ids[i] = i;
    run(values, 64 == 0 ? nullptr : scratch);

:func:`drop_constant_branches` keeps the branch that runs, so what the other one does with its pointers needs no
lowering. The condition is evaluated as an array size is (:mod:`.local_extents`): one that reads a parameter, a
specialization constant or a variable stays. A ``?:`` between numbers of two types stays too: ``true ? i : 1u`` is an
unsigned number.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import program_function_nodes
from .constant_calls import _Unresolved, program_evaluators
from .local_extents import _Folder
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["drop_constant_branches"]


def drop_constant_branches(program) -> None:
    """Replace each ``if`` and ``?:`` of ``program`` whose condition is constant by the branch it takes."""
    branches = _Branches()
    for scope, evaluator in program_evaluators(program):
        branches.fold_scope(scope, evaluator)
    if any(isinstance(node, A.TernaryOpNode) for node, _ in branches.taken.values()):
        _Conversions(program, branches.taken).run_program()
    if branches.taken:
        for function in program_function_nodes(program):
            _replace(function, branches.taken)


def _replace(node, taken):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        while id(child) in taken:
            child = taken[id(child)][1]
            set_child(node, field, key, child)
        if isinstance(child, A.ASTNode):
            _replace(child, taken)


class _Conversions(ScopedWalker):
    """Keeps each ``?:`` that converts the number it chooses."""

    def __init__(self, program, taken):
        super().__init__(program)
        self.taken = taken

    def visit(self, node):
        if id(node) not in self.taken or not isinstance(node, A.TernaryOpNode):
            return
        types = [self.scope.infer(arm) for arm in (node.true_expr, node.false_expr)]
        if None not in types and types[0] != types[1]:
            del self.taken[id(node)]


class _Branches(_Folder):
    def __init__(self):
        super().__init__(False)
        self.taken = {}  # id(node) -> (the node, the branch in its place).

    def fold_type(self, type_node):
        """Array sizes are the business of :mod:`.local_extents`."""

    def walk(self, node):
        if isinstance(node, A.IfNode):
            if not node.else_if_conditions:
                self.choose(node, node.then_branch, node.else_branch)
        elif isinstance(node, A.TernaryOpNode):
            self.choose(node, node.true_expr, node.false_expr)
        super().walk(node)

    def choose(self, node, when_true, when_false):
        try:
            condition = self.evaluate(node.condition).value
        except _Unresolved:
            return
        self.taken[id(node)] = node, (
            when_true if condition else when_false
        ) or A.BlockNode([])
