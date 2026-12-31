"""Calls in loop headers, in the right side of ``&&`` and ``||`` and in a branch of ``?:``, as statements of their own.

A pass that writes the body of a function where it is called has no place for it in an expression that is evaluated
repeatedly or not always. :func:`move_calls_ahead` gives each such call a declaration first::

    while (find(nodes, key)) { key++; }
    if (count > 0 && find(nodes, key)) { hits++; }

    while (true) { const Node* returned_value_0 = find(nodes, key); if (!returned_value_0) break; key++; }
    bool condition_0 = count > 0;
    if (condition_0) { const Node* returned_value_1 = find(nodes, key); condition_0 = returned_value_1 != nullptr; }
    if (condition_0) { hits++; }

:class:`.value_steps.ValueStepSplitter` writes the statements and keeps the order of evaluation. A statement whose
types are unknown keeps its form.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, get_child, set_child
from .value_steps import ValueStepSplitter, ValueStepTypes

__all__ = ["move_calls_ahead"]

_SHORT_CIRCUIT = frozenset({"&&", "||", "and", "or"})
# The parts of a node that run repeatedly, or not whenever the node does.
_OFF_PATH = (
    (A.ForNode, ("condition", "update")),
    (A.WhileNode, ("condition",)),
    (A.DoWhileNode, ("condition",)),
    (A.TernaryOpNode, ("true_expr", "false_expr")),
)


class _Calls(ValueStepTypes):
    """The calls with the ids ``moved`` of functions that return the types ``returned``."""

    def __init__(self, program, returned, moved):
        super().__init__(program)
        self.returned = returned
        self.moved = moved

    def type_of(self, expression):
        return self.returned.get(call_name(expression)) or super().type_of(expression)

    def splits_call(self, node, positions):
        return id(node) in self.moved or super().splits_call(node, positions)


def move_calls_ahead(program, names) -> bool:
    """Give the calls of the functions ``names`` that stand in such places statements; returns whether any was moved."""
    returned = {
        function.name: function.return_type
        for function in iter_functions(program)
        if function.name in names
    }
    moved = set()
    for function in iter_functions(program):
        if function.body is not None:
            _find(function.body, returned, False, moved)
    if not moved:
        return False
    found = _Calls(program, returned, moved)
    found.run_program()
    return bool(ValueStepSplitter(program, found).run())


def _find(root, returned, off_path, moved):
    """Add the ids of the calls of ``returned`` below ``root`` that stand in such places to ``moved``."""
    pending = [(root, off_path)]
    while pending:
        node, off_path = pending.pop()
        if isinstance(node, A.FunctionCallNode) and call_name(node) in returned:
            if off_path:
                moved.add(id(node))
        fields = next(
            (parts for kind, parts in _OFF_PATH if isinstance(node, kind)), ()
        )
        logical = isinstance(node, A.BinaryOpNode) and node.op in _SHORT_CIRCUIT
        if logical:
            fields = ("right",)
            _compare_with_null(node, returned)
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if isinstance(child, A.ASTNode) and not isinstance(child, A.TypeNode):
                pending.append((child, off_path or slot[0] in fields))


def _compare_with_null(node, returned):
    """Write the operands of the logical ``node`` that are pointers as comparisons."""
    for field in ("left", "right"):
        operand = getattr(node, field)
        kind = returned.get(call_name(operand))
        if isinstance(kind, A.PointerType) or getattr(kind, "name", None) == "ptr":
            null = A.IdentifierNode("nullptr")
            set_child(node, field, None, A.BinaryOpNode(operand, "!=", null))
