"""Loops around a workgroup barrier that WGSL cannot see to run equally often, written so that it can.

WGSL refuses a barrier unless every invocation of the workgroup provably reaches it (WGSL section 15.2,
"Uniformity"), and a loop counts as uneven as soon as its condition or a ``continue`` depends on the invocation.
llama.cpp's kernels have two such loops whose invocations stay in step all the same.

A counter that starts and ends at an offset of the invocation makes the same number of rounds everywhere, so the loop
counts without the offset::

    for (uint t = first + lane; t < last + lane; t += C) { ... }

    for (uint t_even = first; t_even < last; t_even += C) { uint t = t_even + lane; ... }

A ``continue`` that only some invocations take skips the rest of the round, which becomes the other branch::

    if (lane >= columns) { continue; } rest      if (lane >= columns) { } else { rest }

:func:`even_out_loops` rewrites both. Offsets have to be values that the function never changes.
"""

from __future__ import annotations

from .. import ast as A
from .builtin_input_reads import stage_entries
from .exits_before_barriers import (
    _jumps,
    _names,
    _nodes,
    _Program,
    _root,
    _statements,
    _Uniformity,
    _written,
    workgroup_parameters,
)
from .hub_types import call_name
from .rewrite import clone

__all__ = ["even_out_loops"]

_TARGETS = frozenset({"wgsl"})
_COMPARISONS = frozenset({"<", "<=", "!="})


class _Loops:
    """Rewrites the loops with barriers of one function."""

    def __init__(self, facts, function, uniform):
        self.facts = facts
        self.function = function
        self.uniform = uniform
        self.values = _Uniformity(facts, function, uniform)
        self.names = {getattr(node, "name", None) for node in _nodes(function.body)}
        self.names |= {parameter.name for parameter in function.parameters or []}
        self.changed = self._changed_names(function.body)
        declared = {}
        for node in _nodes(function.body):
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
        self.constants = {
            name: nodes[0].initial_value
            for name, nodes in declared.items()
            if len(nodes) == 1
            and name not in self.changed
            and nodes[0].initial_value is not None
        }
        self.repeated = {name for name, nodes in declared.items() if len(nodes) > 1}

    def _changed_names(self, body):
        changed = set()
        for node in _nodes(body):
            changed.add(_root(_written(node)))
            if isinstance(node, A.UnaryOpNode) and node.operator == "&":
                changed.add(_root(node.operand))
            elif isinstance(node, A.FunctionCallNode):
                written = self.facts.written_arguments(node)
                if call_name(node) == "buffer_store":
                    written = node.arguments[:1]
                changed.update(map(_root, written))
        return changed

    def run(self):
        loops = [
            node
            for node in _nodes(self.function.body)
            if isinstance(node, (A.ForNode, A.WhileNode))
            and self.facts.synchronizes(node.body)
        ]
        for loop in loops:
            body = self._without_continues(_statements(loop.body))
            if body is not None:
                loop.body = A.BlockNode(body)
        if loops:
            self.values = _Uniformity(self.facts, self.function, self.uniform)
        for loop in loops:
            if isinstance(loop, A.ForNode) and not self.values.value(loop.condition):
                self._count_evenly(loop)

    # A ``continue`` that only some invocations take ----------------------------------------------------------------
    def _without_continues(self, statements):
        """The body with each uneven ``if (c) { ...; continue; }`` in it as a branch, or ``None`` without one."""
        for index, statement in enumerate(statements):
            if (
                not isinstance(statement, A.IfNode)
                or statement.else_branch is not None
                or statement.else_if_conditions
                or self.values.value(statement.condition)
            ):
                continue
            taken = _statements(statement.then_branch)
            if not taken or not isinstance(taken[-1], A.ContinueNode):
                continue
            if any(map(_jumps, taken[:-1])):
                continue
            rest = statements[index + 1 :]
            rest = self._without_continues(rest) or rest
            branch = A.IfNode(
                A.UnaryOpNode("!", statement.condition), A.BlockNode(rest)
            )
            if taken[:-1]:
                branch = A.IfNode(
                    statement.condition,
                    A.BlockNode(taken[:-1]),
                    A.BlockNode(rest),
                )
            branch.source_location = getattr(statement, "source_location", None)
            return [*statements[:index], *([branch] if rest or taken[:-1] else [])]
        return None

    # A counter with an offset ---------------------------------------------------------------------------------------
    def _count_evenly(self, loop):
        counter, condition = loop.init, loop.condition
        update = getattr(loop.update, "expression", loop.update)
        if (
            not isinstance(counter, A.VariableNode)
            or not isinstance(condition, A.BinaryOpNode)
            or condition.operator not in _COMPARISONS
            or not isinstance(condition.left, A.IdentifierNode)
            or condition.left.name != counter.name
            or not isinstance(update, A.AssignmentNode)
            or _root(update.target) != counter.name
            or update.operator not in ("+=", "-=")
            or not self.values.value(update.value)
            or counter.name in self._changed_names(loop.body)
        ):
            return
        first = self._terms(counter.initial_value)
        last = self._terms(condition.right)
        if first is None or last is None:
            return
        offsets = [[], []]
        shared = [[], []]
        for side, terms in enumerate((first, last)):
            for term in terms:
                even = self.values.value(term)
                (shared if even else offsets)[side].append(term)
        if not offsets[0] or not all(
            isinstance(term, A.IdentifierNode) for term in offsets[0] + offsets[1]
        ):
            return
        if sorted(term.name for term in offsets[0]) != sorted(
            term.name for term in offsets[1]
        ):
            return
        name = f"{counter.name}_even"
        while name in self.names:
            name += "_"
        self.names.add(name)
        own = A.VariableNode(
            counter.name,
            clone(counter.var_type),
            _sum([A.IdentifierNode(name), *offsets[0]]),
        )
        counter.name = name
        counter.initial_value = _sum(shared[0])
        condition.left = A.IdentifierNode(name)
        condition.right = _sum(shared[1])
        update.target = A.IdentifierNode(name)
        loop.body = A.BlockNode([own, *_statements(loop.body)])

    def _terms(self, value):
        """What ``value`` adds up, with constants of the function that vary read in place, or ``None``."""
        if isinstance(value, A.BinaryOpNode) and value.operator == "+":
            left, right = self._terms(value.left), self._terms(value.right)
            return None if left is None or right is None else left + right
        if _names(value) & (self.changed | self.repeated):
            return None
        if isinstance(value, A.IdentifierNode) and not self.values.value(value):
            held = self.constants.get(value.name)
            if isinstance(held, A.BinaryOpNode) and held.operator == "+":
                return self._terms(held)
        return [value]


def _sum(terms):
    if not terms:
        return A.LiteralNode(0, A.PrimitiveType("int"))
    result = clone(terms[0])
    for term in terms[1:]:
        result = A.BinaryOpNode(result, "+", clone(term))
    return result


def even_out_loops(program, target) -> None:
    """Rewrite the loops with a barrier in ``program`` whose rounds WGSL takes for uneven."""
    if target not in _TARGETS:
        return
    kernels = [entry for entry in stage_entries(program) if entry[0] == "compute"]
    if not kernels:
        return
    facts = _Program(program, target)
    if not facts.synchronizing:
        return
    for function, uniform in workgroup_parameters(facts, kernels).values():
        if isinstance(function, A.FunctionNode) and function.body is not None:
            if facts.synchronizes(function.body):
                _Loops(facts, function, uniform).run()
