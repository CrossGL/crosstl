"""Slang's ``defer``: statements that run whenever control leaves their scope.

CrossGL has no such statement, so the deferred statements are written out at every way out of the scope: its end, and
each ``return``, ``break`` and ``continue`` that leaves it, the last ``defer`` first. A returned value is computed
before they run.
"""

from __future__ import annotations

import copy

from .slang_errors import statement_list
from .slang_object_nodes import ObjectProblem, nodes_below, reference
from .SlangAst import (
    AssignmentNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    DeferNode,
    DoWhileNode,
    ForNode,
    IfNode,
    ReturnNode,
    SwitchNode,
    VariableNode,
    WhileNode,
)

__all__ = ["lower_defers"]

_LOOPS = (ForNode, WhileNode, DoWhileNode)
_EXITS = (ReturnNode, BreakNode, ContinueNode)


class _Scope:
    def __init__(self, around=None):
        # The loop or ``switch`` this is the body of.
        self.around = around
        self.deferred = []
        self.declared = set()


class _Defers:
    def __init__(self, function):
        self.function = function
        self.names = {
            item.name
            for item in nodes_below([function.params, function.body])
            if isinstance(item, VariableNode)
        }
        self.scopes = []
        # The first scope that belongs to the ``defer`` being rewritten, which no statement in it may leave.
        self.floor = 0

    def statements(self, items, around=None):
        scope = _Scope(around)
        self.scopes.append(scope)
        made = []
        for item in items:
            if isinstance(item, DeferNode):
                body = statement_list(item.body)
                floor, self.floor = self.floor, len(self.scopes)
                self.statements(body)
                self.floor = floor
                scope.deferred.append(body)
                continue
            self.declare(item, scope)
            made.extend(self.statement(item))
        if not (made and isinstance(made[-1], _EXITS)):
            made.extend(self.leaving(len(self.scopes) - 1))
        self.scopes.pop()
        items[:] = made

    def declare(self, item, scope):
        for node in item if isinstance(item, list) else [item]:
            node = node.left if isinstance(node, AssignmentNode) else node
            if isinstance(node, VariableNode) and node.vtype:
                scope.declared.add(node.name)

    def leaving(self, outermost):
        """The deferred statements of the open scopes from the innermost to ``outermost``."""
        made, inner = [], set()
        for scope in reversed(self.scopes[outermost:]):
            for body in reversed(scope.deferred):
                if inner & {
                    item.name
                    for item in nodes_below(body)
                    if isinstance(item, VariableNode)
                }:
                    raise ObjectProblem(
                        "a 'defer' statement that names a variable an inner scope declares again"
                    )
                made.append(BlockNode(copy.deepcopy(body)))
            inner |= scope.declared
        return made

    def statement(self, node):
        if isinstance(node, ReturnNode):
            self.refuse_leaving(0)
            deferred = self.leaving(0)
            if not deferred or node.value is None:
                return [*deferred, node]
            name = "returned"
            while name in self.names:
                name += "_"
            self.names.add(name)
            kept = VariableNode(self.function.return_type, name)
            return [
                AssignmentNode(kept, node.value),
                *deferred,
                ReturnNode(reference(name)),
            ]
        if isinstance(node, (BreakNode, ContinueNode)):
            label = getattr(node, "target_label", None)
            for index in range(len(self.scopes) - 1, -1, -1):
                around = self.scopes[index].around
                if around is None:
                    continue
                if label:
                    if getattr(around, "label", None) == label:
                        return self.jump(node, index)
                elif isinstance(node, BreakNode) or not isinstance(around, SwitchNode):
                    return self.jump(node, index)
            self.refuse_leaving(0)
            return [node]
        if isinstance(node, BlockNode):
            self.statements(node.statements, node)
        elif isinstance(node, _LOOPS):
            node.body = statement_list(node.body)
            self.statements(node.body, node)
        elif isinstance(node, IfNode):
            self.branch(node)
        elif isinstance(node, SwitchNode):
            seen = set()
            for case in (*getattr(node, "ordered_cases", ()), *node.cases):
                if id(case.statements) not in seen:
                    seen.add(id(case.statements))
                    self.statements(case.statements, node)
            if node.default_case and id(node.default_case) not in seen:
                self.statements(node.default_case, node)
        return [node]

    def jump(self, node, index):
        self.refuse_leaving(index)
        return [*self.leaving(index), node]

    def refuse_leaving(self, index):
        if index < self.floor:
            raise ObjectProblem("a 'defer' statement that leaves its scope")

    def branch(self, node):
        node.if_body = statement_list(node.if_body)
        self.statements(node.if_body)
        if isinstance(node.else_body, IfNode):
            self.branch(node.else_body)
        elif node.else_body is not None:
            node.else_body = statement_list(node.else_body)
            self.statements(node.else_body)


def lower_defers(functions) -> None:
    """Write out the deferred statements of ``functions`` in place."""
    for function in functions:
        if any(isinstance(node, DeferNode) for node in nodes_below(function.body)):
            body = statement_list(function.body)
            _Defers(function).statements(body)
            function.body = body
