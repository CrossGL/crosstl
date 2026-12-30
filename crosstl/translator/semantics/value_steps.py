"""Steps of buffer elements and assignments to them inside expressions, for buffers that are read and written by calls.

``old = b.count++`` changes ``b.count`` within an expression. A target that reads an element with one call and stores it
with another, because the buffer holds words or bytes there, has no expression for that. :class:`ValueStepSplitter`
writes the change as statements in front of the one that uses its value::

    uint prior_value_0 = b.count; b.count = prior_value_0 + 1; old = prior_value_0;

The operands of an expression are evaluated from the left to the right, so what stands before the change and could tell
that it happened is evaluated before it: ``get() + b.count++`` keeps the result of a function that reads ``b.count`` in a
local first. The right side of ``&&`` and ``||`` and a branch of ``?:`` that holds a change become an ``if``, and the
condition of a loop moves into its body. The target and the value of an assignment follow the order of the source language
(:mod:`.assignment_order`).

A statement keeps its form where a type is unknown, in a ``for`` update and in the condition of a ``do`` loop with a
``continue``. The generators refuse what stays.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .assignment_order import assignment_order
from .expression_effects import LazyExpressionEffects
from .hub_types import call_name, type_from_node
from .lane_reads import type_spelling
from .match_values import type_node
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .statement_split import StatementSplitter, expression_statement, subtree

__all__ = ["STEPS", "ValueStepSplitter", "ValueStepTypes", "place_path"]

STEPS = {"++": "+", "--": "-"}
_SHORT_CIRCUIT = frozenset({"&&", "||", "and", "or"})
_LOOPS = (A.WhileNode, A.ForNode, A.DoWhileNode)
# The expression that a statement evaluates once, before anything it contains runs.
_EVALUATED = (
    (A.ReturnNode, "value"),
    (A.IfNode, "condition"),
    (A.SwitchNode, "expression"),
    (A.VariableNode, "initial_value"),
    (A.ExpressionStatementNode, "expression"),
)
_NOT_ENTERED = (A.LambdaNode, A.MatchNode, A.StatementNode)


class _Unordered(Exception):
    """The statement has a form or a type that the splitter cannot write out."""


def place_path(place):
    """``(root, members)``: the variable ``place`` is rooted at and the members it selects, outermost first."""
    members = []
    while True:
        if isinstance(place, A.IdentifierNode):
            return place.name, tuple(reversed(members))
        if isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            members.append(str(place.member))
            place = place.object_expr
        elif isinstance(place, A.SwizzleNode):
            members.append(str(place.components))
            place = place.vector_expr
        else:
            return None, ()


def _changed_place(node):
    """The place that a step or an assignment changes, or ``None`` for another node."""
    if isinstance(node, A.AssignmentNode):
        return node.target
    if isinstance(node, A.UnaryOpNode) and node.op in STEPS:
        return node.operand
    return None


class ValueStepTypes(ScopedWalker):
    """Finds the changes of buffer elements inside expressions, and the types of what is evaluated beside them."""

    def __init__(self, program):
        super().__init__(program)
        # ``id`` of a node -> it and its type, and the nodes that are such a change or hold one.
        self.types = {}
        self.holders = {}
        self.changes = {}

    def is_buffer(self, name, declared):
        """Whether ``name``, which has the type ``declared`` in the current scope, is such a buffer."""
        return False

    def visit(self, node):
        place = _changed_place(node)
        if place is not None:
            root = place_path(place)[0]
            if root is not None and self.is_buffer(root, self.scope.lookup(root)):
                self.changes[id(node)] = self.holders[id(node)] = node
                self.record(node, place)
        if isinstance(node, A.StatementNode) and not isinstance(node, A.AssignmentNode):
            return
        before = []
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if id(child) in self.holders:
                self.holders[id(node)] = node
                for earlier in before:
                    self.record(earlier, earlier)
            if isinstance(child, A.ASTNode) and not isinstance(child, A.TypeNode):
                before.append(child)
        if id(node) in self.holders and isinstance(node, A.TernaryOpNode):
            self.record(node, node)
            self.record(node.condition, node.condition)

    def record(self, node, typed):
        if id(node) not in self.types:
            self.types[id(node)] = node, self.type_of(typed)

    def type_of(self, expression):
        declared = self.scope.node_type(expression)
        inferred = self.scope.infer(expression)
        return declared if inferred is None else type_node(inferred)


class ValueStepSplitter(StatementSplitter):
    """Splits the statements that hold the changes ``found``, a :class:`ValueStepTypes` that ran."""

    def __init__(self, program, found):
        super().__init__(program)
        self.found = found
        self.effects = LazyExpressionEffects(program)
        self.target_first = assignment_order(program).target_first

    def holds(self, node):
        return id(node) in self.found.holders

    def type_of(self, node):
        declared = self.found.types.get(id(node), (None, None))[1]
        if declared is None:
            raise _Unordered
        return declared

    # Statements -------------------------------------------------------------------------------

    def parts(self, statement):
        before = []
        try:
            if isinstance(statement, _LOOPS):
                return self.loop(statement, before)
            holder = statement
            if isinstance(statement, (A.AssignmentNode, A.UnaryOpNode)):
                holder = expression_statement(statement)
            field = next(
                (field for kind, field in _EVALUATED if isinstance(holder, kind)), None
            )
            if field is None or not self.holds(getattr(holder, field, None)):
                return None
            expression = getattr(holder, field)
            alone = isinstance(holder, A.ExpressionStatementNode) and not getattr(
                holder, "is_tail_expression", False
            )
            if alone:
                changed = self.statement(expression, before)
            else:
                changed = self.value(expression, before)
        except _Unordered:
            return None
        if not before:
            return None
        set_child(holder, field, None, changed)
        return [*before, holder]

    def loop(self, loop, before):
        if isinstance(loop, A.ForNode) and isinstance(loop.init, A.VariableNode):
            if self.holds(loop.init.initial_value):
                first = self.value(loop.init.initial_value, before)
                set_child(loop.init, "initial_value", None, first)
        if self.holds(loop.condition):
            body = loop.body
            inner = [] if body is None else [body]
            if isinstance(body, A.BlockNode):
                inner = list(body.statements)
            tested_last = isinstance(loop, A.DoWhileNode)
            if tested_last and _continues(body):
                raise _Unordered
            test = []
            condition = self.value(loop.condition, test)
            leave = A.IfNode(
                A.UnaryOpNode("!", condition), A.BlockNode([A.BreakNode()])
            )
            test.append(leave)
            always = None
            if not isinstance(loop, A.ForNode):
                always = A.LiteralNode(True, A.PrimitiveType("bool"))
            set_child(loop, "condition", None, always)
            statements = [*inner, *test] if tested_last else [*test, *inner]
            set_child(loop, "body", None, A.BlockNode(statements))
            return [*before, loop]
        return [*before, loop] if before else None

    def statement(self, node, before):
        """``node``, whose own value is not used, with the changes inside it moved to ``before``."""
        if isinstance(node, A.CommaExpressionNode):
            *first, last = node.expressions
            for part in first:
                before.append(expression_statement(self.statement(part, before)))
            return self.statement(last, before)
        if isinstance(node, A.AssignmentNode):
            target, value = self.sides(node, before)
            return _with(node, {("target", None): target, ("value", None): value})
        if id(node) in self.found.changes:
            return _with(node, {("operand", None): self.place(node.operand, before)})
        return self.value(node, before)

    def sides(self, node, before):
        """The target and the value of the assignment ``node``, evaluated in the order of the source language."""
        target, value = node.target, node.value
        compound = node.operator != "="
        if self.target_first:
            if self.holds(value) and self.disturbs(value, target, whole=compound):
                raise _Unordered
            target = self.place(target, before)
            return target, self.value(value, before)
        if self.holds(target) and self.disturbs(target, value, whole=False):
            raise _Unordered
        if compound and self.holds(value) and self.disturbs(value, target, whole=True):
            raise _Unordered
        value = self.value(value, before)
        return self.place(target, before), value

    def disturbs(self, later, earlier, whole):
        """Whether moving the changes in ``later`` in front of ``earlier`` could change either; of the target of a
        plain assignment only the indices are read."""
        if whole:
            return self.conflict(later, earlier)
        return any(self.conflict(later, index) for index in _indices(earlier))

    # Expressions ------------------------------------------------------------------------------

    def place(self, node, before):
        """The place ``node`` with the changes in its indices moved to ``before``."""
        if not self.holds(node):
            return node
        if isinstance(node, A.ArrayAccessNode):
            if self.holds(node.index_expr) and any(
                self.conflict(node.index_expr, index)
                for index in _indices(node.array_expr)
            ):
                raise _Unordered
            array = self.place(node.array_expr, before)
            index = self.value(node.index_expr, before)
            return _with(
                node, {("array_expr", None): array, ("index_expr", None): index}
            )
        for field in ("object_expr", "vector_expr"):
            if hasattr(node, field):
                return _with(
                    node, {(field, None): self.place(getattr(node, field), before)}
                )
        raise _Unordered

    def value(self, node, before):
        """``node`` with the changes inside it moved to ``before``."""
        if not self.holds(node):
            return node
        if id(node) in self.found.changes:
            return self.change(node, before)
        if isinstance(node, _NOT_ENTERED):
            raise _Unordered
        if isinstance(node, A.CommaExpressionNode):
            *first, last = node.expressions
            for part in first:
                before.append(expression_statement(self.statement(part, before)))
            return self.value(last, before)
        if isinstance(node, A.BinaryOpNode) and node.op in _SHORT_CIRCUIT:
            return self.short_circuit(node, before)
        if isinstance(node, A.TernaryOpNode):
            return self.choice(node, before)
        return self.operands(node, before)

    def operands(self, node, before):
        """``node`` with its operands evaluated from the left to the right."""
        written, earlier = {}, []
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if not isinstance(child, A.ASTNode) or isinstance(child, A.TypeNode):
                continue
            if self.holds(child):
                for index, (other, original) in enumerate(earlier):
                    if original is not None and self.conflict(child, original):
                        kept = self.local(
                            "operand",
                            self.type_of(original),
                            written.get(other, original),
                        )
                        before.append(kept)
                        written[other] = A.IdentifierNode(kept.name)
                        earlier[index] = other, None
                written[slot] = self.value(child, before)
            if not (slot[0] == "function" and isinstance(child, A.IdentifierNode)):
                earlier.append((slot, child))
        return _with(node, written)

    def short_circuit(self, node, before):
        left = self.value(node.left, before)
        inner = []
        right = self.value(node.right, inner)
        if not inner:
            return _with(node, {("left", None): left, ("right", None): right})
        kept = self.local("condition", A.PrimitiveType("bool"), left)
        reads = A.IdentifierNode(kept.name)
        if node.op in ("||", "or"):
            reads = A.UnaryOpNode("!", reads)
        inner.append(_store(kept.name, right))
        before.extend([kept, A.IfNode(reads, A.BlockNode(inner))])
        return A.IdentifierNode(kept.name)

    def choice(self, node, before):
        condition = self.value(node.condition, before)
        first, second = [], []
        true_value = self.value(node.true_expr, first)
        false_value = self.value(node.false_expr, second)
        if not first and not second:
            return _with(
                node,
                {
                    ("condition", None): condition,
                    ("true_expr", None): true_value,
                    ("false_expr", None): false_value,
                },
            )
        tested = type_from_node(self.type_of(node.condition))
        if tested is None or tested.lanes != 1:
            raise _Unordered
        kept = self.local("chosen", self.type_of(node), None)
        first.append(_store(kept.name, true_value))
        second.append(_store(kept.name, false_value))
        before.extend(
            [kept, A.IfNode(condition, A.BlockNode(first), A.BlockNode(second))]
        )
        return A.IdentifierNode(kept.name)

    def change(self, node, before):
        """Add the statements that perform the change ``node`` to ``before``; returns its value."""
        declared = self.type_of(node)
        if isinstance(node, A.AssignmentNode):
            place, value = self.sides(node, before)
            if node.operator != "=":
                value = A.BinaryOpNode(clone(place), node.operator[:-1], value)
            prefix, postfix = "assigned_value", False
        else:
            place, value = self.place(node.operand, before), None
            postfix = bool(getattr(node, "is_postfix", False))
            prefix = "prior_value" if postfix else "stepped_value"
            value = clone(place)
            if not postfix:
                value = A.BinaryOpNode(value, STEPS[node.op], _one(declared))
        if not is_pure(place):
            raise _Unordered
        if not postfix:
            value = _converted(value, declared)
        kept = self.local(prefix, declared, value)
        stored = A.IdentifierNode(kept.name)
        if postfix:
            stepped = A.BinaryOpNode(stored, STEPS[node.op], _one(declared))
            stored = _converted(stepped, declared)
        assignment = A.AssignmentNode(clone(place), stored)
        before.extend([kept, expression_statement(assignment)])
        return A.IdentifierNode(kept.name)

    def conflict(self, later, earlier):
        """Whether it matters that the changes in ``later`` run before ``earlier``, which the source evaluates first."""
        later_reads, later_writes = self.effects.of(later)
        reads, writes = self.effects.of(earlier)
        if not (later_writes & (reads | writes) or later_reads & writes):
            return False
        if any(isinstance(node, A.FunctionCallNode) for node in subtree(earlier)):
            return True
        if any(
            isinstance(node, A.FunctionCallNode)
            and call_name(node) in self.effects.effects.groups
            for node in subtree(later)
        ):
            return True
        return _paths_conflict(later, earlier) or _paths_conflict(earlier, later)


def _continues(node):
    """Whether ``node``, the body of a loop, holds a ``continue`` of that loop."""
    if isinstance(node, A.ContinueNode):
        return True
    if not isinstance(node, A.ASTNode) or isinstance(node, _LOOPS):
        return False
    return any(_continues(get_child(node, *slot)) for slot in child_slot_list(node))


def _paths_conflict(changed, other):
    """Whether a change in ``changed`` names a place that ``other`` names, whatever the indices are."""
    changes = [
        place_path(place)
        for place in map(_changed_place, subtree(changed))
        if place is not None
    ]
    places = _named_places(other)
    return any(_may_overlap(change, place) for change in changes for place in places)


def _named_places(root):
    found, pending = [], [root]
    while pending:
        node = pending.pop()
        if not isinstance(node, A.ASTNode):
            continue
        path = place_path(node)
        if path[0] is None:
            pending.extend(get_child(node, *slot) for slot in child_slot_list(node))
            continue
        found.append(path)
        pending.extend(_indices(node))
    return found


def _may_overlap(first, second):
    """Whether two paths can name the same bytes. Lanes of a vector are members of one another."""
    if first[0] != second[0] or None in (first[0], second[0]):
        return first[0] is None or second[0] is None
    for left, right in zip(first[1], second[1]):
        if left != right:
            return _is_swizzle(left) and _is_swizzle(right)
    return True


def _is_swizzle(member):
    return len(member) <= 4 and any(
        set(member) <= set(letters) for letters in ("xyzw", "rgba", "stpq")
    )


def _indices(place):
    """The expressions that index something in ``place``."""
    found = []
    while True:
        if isinstance(place, A.ArrayAccessNode):
            found.append(place.index_expr)
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.SwizzleNode):
            place = place.vector_expr
        else:
            return found


def _with(node, children):
    """A copy of ``node`` with ``children``, a new child by slot; the node itself stays as it is."""
    if all(get_child(node, *slot) is child for slot, child in children.items()):
        return node
    made = copy.copy(node)
    for name, value in list(vars(made).items()):
        if isinstance(value, list):
            shared = [other for other, held in vars(made).items() if held is value]
            fresh = list(value)
            for other in shared:
                setattr(made, other, fresh)
    for (field, key), child in children.items():
        set_child(made, field, key, child)
    return made


def _store(name, value):
    return expression_statement(A.AssignmentNode(A.IdentifierNode(name), value))


def _one(declared):
    matrix = isinstance(declared, A.MatrixType)
    value = None if matrix else type_from_node(declared)
    if matrix or value is not None and value.kind == "f":
        return A.LiteralNode(1.0, A.PrimitiveType("float"))
    kind = "uint" if value is not None and value.kind == "u" else "int"
    return A.LiteralNode(1, A.PrimitiveType(kind))


def _converted(value, declared):
    """``value`` as the scalar or vector type ``declared``."""
    found = None if isinstance(declared, A.MatrixType) else type_from_node(declared)
    spelling = found and type_spelling(found)
    return call(spelling, [value]) if spelling else value
