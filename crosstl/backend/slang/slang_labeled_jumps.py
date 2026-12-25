"""Slang's labeled ``break``, written with a flag.

``break outer;`` leaves the statement labeled ``outer`` from inside other loops. CrossGL breaks out of one loop at a
time, so the jump sets a flag and leaves the innermost loop or ``switch``, and a test of the flag after each statement
it was in leaves the next one.
"""

from __future__ import annotations

from .slang_object_nodes import nodes_below, reference
from .SlangAst import (
    AssignmentNode,
    ASTNode,
    BlockNode,
    BreakNode,
    DoWhileNode,
    ForNode,
    IfNode,
    SwitchNode,
    VariableNode,
    WhileNode,
)

__all__ = ["lower_labeled_jumps"]

_LOOPS = (ForNode, WhileNode, DoWhileNode)
_BREAKABLE = (*_LOOPS, SwitchNode)


def _jumps(node, label):
    return [
        item
        for item in nodes_below(node)
        if isinstance(item, BreakNode) and getattr(item, "target_label", None) == label
    ]


def _statement_lists(node):
    """The statement lists directly in ``node``, each once, without entering a nested loop or ``switch``."""
    seen = set()
    for value in vars(node).values():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, BlockNode):
                value_lists = [item.statements]
            elif isinstance(item, ASTNode) and not isinstance(item, _BREAKABLE):
                value_lists = list(_statement_lists(item))
            else:
                continue
            for found in value_lists:
                if id(found) not in seen:
                    seen.add(id(found))
                    yield found
        if (
            isinstance(value, list)
            and id(value) not in seen
            and any(isinstance(item, ASTNode) for item in value)
        ):
            seen.add(id(value))
            yield value


class _LabeledJumps:
    def __init__(self, names):
        self.names = names

    def flag(self, label):
        name = f"left_{label}"
        while name in self.names:
            name += "_"
        self.names.add(name)
        return name

    def lists(self, items):
        """Rewrite the labeled statements of a statement list and of every list below it."""
        written = []
        for item in items:
            label = getattr(item, "label", None)
            if label and _jumps(item, label):
                item = self.labeled(item, label, written)
            written.append(item)
        items[:] = written
        for item in list(items):
            for found in self.below(item):
                self.lists(found)

    def below(self, node):
        if isinstance(node, BlockNode):
            return [node.statements]
        if not isinstance(node, ASTNode):
            return []
        return list(_statement_lists(node))

    def labeled(self, node, label, written):
        if not isinstance(node, _BREAKABLE):
            return node
        name = None
        if any(
            _jumps(item, label)
            for found in self.below(node)
            for statement in found
            for item in nodes_below(statement)
            if isinstance(item, _BREAKABLE)
        ):
            name = self.flag(label)
            written.append(AssignmentNode(VariableNode("bool", name), "false"))
        self.replace(node, label, name, nested=False)
        return node

    def replace(self, node, label, name, nested):
        """Replace the jumps to ``label`` below the loop or ``switch`` ``node``."""
        for items in self.below(node):
            written = []
            for item in items:
                if (
                    isinstance(item, BreakNode)
                    and getattr(item, "target_label", None) == label
                ):
                    if nested:
                        written.append(AssignmentNode(reference(name), "true"))
                    written.append(BreakNode())
                    continue
                written.append(item)
                if isinstance(item, _BREAKABLE) and _jumps(item, label):
                    self.replace(item, label, name, nested=True)
                    written.append(IfNode(reference(name), [BreakNode()], None))
            items[:] = written


def lower_labeled_jumps(functions) -> None:
    """Rewrite the labeled jumps of ``functions`` in place."""
    for function in functions:
        body = function.body
        if isinstance(body, BlockNode):
            body = body.statements
        if not isinstance(body, list):
            continue
        nodes = list(nodes_below(body))
        if any(
            isinstance(item, BreakNode) and getattr(item, "target_label", None)
            for item in nodes
        ):
            names = {item.name for item in nodes if isinstance(item, VariableNode)}
            _LabeledJumps(names).lists(body)
