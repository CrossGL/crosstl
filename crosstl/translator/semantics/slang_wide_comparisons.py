"""``a < b`` of 64-bit unsigned numbers that slangc computes itself.

slangc 2026.20 compares two constant ``uint64_t`` as if they had a sign: ``~0ull > 5`` is false, also where the
constants stand in variables that nothing writes to again. A constant bit operation it computes rightly, so such a
comparison is written with the sign bits flipped, as signed numbers: ``int64_t(a ^ MIN) < int64_t(b ^ MIN)``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import (
    HubType,
    arithmetic_result,
    call_name,
    is_pure_callee,
)
from .memory_places import root_name
from .rewrite import call, iter_subtree_nodes
from .scoped_walk import ScopedWalker

__all__ = ["compare_wide_constants"]

_ORDER = frozenset({"<", "<=", ">", ">="})
_SIGN = 1 << 63
_UINT64 = HubType("u", 64)


def compare_wide_constants(program) -> None:
    """Write the ordered comparisons of constant 64-bit unsigned numbers in ``program`` as signed ones."""
    _Comparisons(program).run_program()


class _Comparisons(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.program_values = {
            **{
                variable.name: [getattr(variable, "initial_value", None)]
                for variable in getattr(program, "global_variables", None) or []
                if getattr(variable, "name", None)
            },
            **{
                constant.name: [constant.value]
                for constant in getattr(program, "constants", None) or []
            },
        }
        self.values = {}

    def run(self, function, stage):
        self.values = {**self.program_values, **_unwritten_values(function)}
        super().run(function, stage)

    def visit(self, node):
        if not isinstance(node, A.BinaryOpNode) or node.op not in _ORDER:
            return
        operands = node.left, node.right
        if not all(self.is_constant(operand, frozenset()) for operand in operands):
            return
        types = [self.scope.infer(operand) for operand in operands]
        if arithmetic_result(*types) == _UINT64:
            node.left, node.right = map(_signed, operands)

    def is_constant(self, node, reading):
        """Whether slangc may know the value of ``node``; ``reading`` holds the variables whose values are looked at."""
        if isinstance(node, A.LiteralNode):
            return True
        if isinstance(node, A.IdentifierNode):
            values = self.values.get(node.name)
            return (
                bool(values)
                and node.name not in reading
                and all(
                    self.is_constant(value, reading | {node.name}) for value in values
                )
            )
        if isinstance(node, A.UnaryOpNode):
            operands = [node.operand]
        elif isinstance(node, A.BinaryOpNode):
            operands = [node.left, node.right]
        elif isinstance(node, A.TernaryOpNode):
            operands = [node.condition, node.true_expr, node.false_expr]
        elif isinstance(node, A.CastNode):
            operands = [node.expression]
        elif isinstance(node, A.ConstructorNode) or (
            isinstance(node, A.FunctionCallNode) and is_pure_callee(call_name(node))
        ):
            operands = node.arguments or []
        else:
            return False
        return all(self.is_constant(operand, reading) for operand in operands)


def _unwritten_values(function):
    """Name -> initial values of the variables of ``function``, none of them for one that is assigned to later.

    One that a call writes to counts as constant too, which costs its comparisons two operations.
    """
    values, written = {}, set()
    for parameter in getattr(function, "parameters", None) or []:
        written.add(parameter.name)
    for node in iter_subtree_nodes(function.body):
        if isinstance(node, A.VariableNode):
            values.setdefault(node.name, []).append(node.initial_value)
        elif isinstance(node, A.AssignmentNode):
            written.add(root_name(node.target))
        elif isinstance(node, A.UnaryOpNode) and node.op in {"++", "--", "&"}:
            written.add(root_name(node.operand))
    return {**values, **dict.fromkeys(written, ())}


def _signed(operand):
    flipped = A.BinaryOpNode(
        call("uint64_t", [operand]),
        "^",
        A.LiteralNode(_SIGN, A.PrimitiveType("uint64_t")),
    )
    return call("int64_t", [flipped])
