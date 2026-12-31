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

A call that writes such an element through an ``out`` or ``inout`` parameter is a change too. It moves to a declaration,
``uint returned_value_0 = grow(b.count);``, whose copies in and out the targets write. Where another argument changes the
element, ``grow(b.count, b.count++)``, the copies are written here, because the first argument has its value already.

A ``for`` update that holds a change, and the condition of a ``do`` loop with a ``continue``, run at the start of every
pass but the first. A statement keeps its form where a type is unknown. The generators refuse what stays.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .assignment_order import assignment_order
from .expression_effects import LazyExpressionEffects
from .hub_types import call_name, iter_functions, type_from_node
from .lane_reads import type_spelling
from .match_values import type_node
from .rewrite import (
    call,
    child_slot_list,
    child_values,
    clone,
    get_child,
    is_pure,
    set_child,
)
from .scoped_walk import ScopedWalker
from .statement_split import (
    StatementSplitter,
    expression_statement,
    header_parts,
    subtree,
)
from .subscript_order import evaluated_subscripts
from .written_stage_inputs import INTRINSIC_OUTPUT_ARGUMENTS

__all__ = [
    "STEPS",
    "ValueStepSplitter",
    "ValueStepTypes",
    "changed_place",
    "has_effects",
    "indices",
    "is_kept_index",
    "place_path",
    "written_positions",
]

STEPS = {"++": "+", "--": "-"}
_SHORT_CIRCUIT = frozenset({"&&", "||", "and", "or"})
# Marks the name of a local that holds an index: nothing writes it after its declaration.
_KEPT_INDEX = "cgl_kept_index"
_LOOPS = (A.WhileNode, A.ForNode, A.DoWhileNode)
# The expression that a statement evaluates once, before anything it contains runs.
_EVALUATED = (
    (A.ReturnNode, "value"),
    (A.IfNode, "condition"),
    (A.SwitchNode, "expression"),
    (A.VariableNode, "initial_value"),
    (A.ExpressionStatementNode, "expression"),
)
_WRITABLE = frozenset({"out", "inout"})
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


def written_positions(program):
    """``(name, argument count) -> positions`` of the arguments that the functions of that name write."""
    written = {
        (name, positions[-1] + 1): positions
        for name, positions in INTRINSIC_OUTPUT_ARGUMENTS.items()
    }
    for function in iter_functions(program):
        parameters = getattr(function, "parameters", None) or []
        key = function.name, len(parameters)
        positions = {
            position
            for position, parameter in enumerate(parameters)
            if _qualifiers(parameter) & _WRITABLE
        }
        if positions or key in written:
            written[key] = sorted(positions.union(written.get(key, ())))
    return written


def _qualifiers(parameter):
    return {str(item).lower() for item in getattr(parameter, "qualifiers", None) or []}


def has_effects(node, effects):
    """Whether evaluating ``node`` changes something, by the :class:`.LazyExpressionEffects` of its program."""
    return bool(effects.of(node)[1]) or any(map(_is_atomic, subtree(node)))


def _is_atomic(node):
    return (
        isinstance(node, A.FunctionCallNode)
        and str(call_name(node)).startswith("atomic")
        and bool(node.arguments)
    )


def is_kept_index(node):
    """Whether ``node`` names a local that :class:`ValueStepSplitter` made for an index, so its value never changes."""
    return isinstance(node, A.IdentifierNode) and bool(node.get_annotation(_KEPT_INDEX))


def changed_place(node):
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
        # ``id`` of a call that is such a change -> the positions of the arguments that it writes.
        self.calls = {}
        # ``id`` of a place -> it and its subscripts in the order of their evaluation: a place that a call writes, or
        # one of ``accesses``, whose indices change one another, ``grid[i][i++]``.
        self.subscripts = {}
        self.accesses = set()
        # ``id`` of an index that is evaluated once, into a local, because the target reads or stores the place in parts.
        self.kept_indices = set()
        self.order = assignment_order(program)
        self.written = written_positions(program)

    def is_buffer(self, name, declared):
        """Whether ``name``, which has the type ``declared`` in the current scope, is such a buffer."""
        return False

    def visit(self, node, slots=None):
        place = changed_place(node)
        if place is not None:
            if self.is_element(place) or self.stores_change(node):
                self.changes[id(node)] = self.holders[id(node)] = node
                self.record(node, place)
        elif isinstance(node, (A.FunctionCallNode, A.ConstructorNode)):
            self.visit_call(node)
        elif isinstance(node, A.ArrayAccessNode):
            self.visit_access(node)
        if isinstance(node, A.StatementNode) and not isinstance(node, A.AssignmentNode):
            return
        if slots is None:
            slots = child_slot_list(node)
        before = []
        for slot in slots:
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

    def splits_access(self, node, subscripts):
        """Whether the place ``node`` with ``subscripts``, in the order of their evaluation, needs indices from locals."""
        return any(id(access.index_expr) in self.holders for access in subscripts[1:])

    def visit_access(self, node):
        if not indices(node.array_expr):
            return
        subscripts = self.evaluated(node)
        if not self.splits_access(node, subscripts):
            return
        self.holders[id(node)] = node
        self.accesses.add(id(node))
        self.record_place(node, subscripts)

    def evaluated(self, place):
        return evaluated_subscripts(place, self.order, self.scope.node_type)

    def record_place(self, place, subscripts):
        self.subscripts[id(place)] = place, subscripts
        for access in subscripts:
            self.record(access.index_expr, access.index_expr)

    def is_element(self, place):
        """Whether ``place`` is a part of such a buffer."""
        root = place_path(place)[0]
        return root is not None and self.is_buffer(root, self.scope.lookup(root))

    def stores_change(self, node):
        """Whether ``node`` is an assignment to another variable, ``x = b.count++``, that holds a change."""
        return isinstance(node, A.AssignmentNode) and any(
            id(side) in self.holders for side in (node.target, node.value)
        )

    def splits_call(self, node, positions):
        """Whether the call ``node``, which writes its arguments at ``positions``, needs a statement of its own."""
        if positions and any(
            id(argument) in self.holders for argument in node.arguments
        ):
            return True
        return any(self.is_element(node.arguments[position]) for position in positions)

    def visit_call(self, node):
        positions = ()
        if isinstance(node, A.FunctionCallNode):
            positions = self.written.get((call_name(node), len(node.arguments)), ())
        if not self.splits_call(node, positions):
            return
        self.calls[id(node)] = positions
        self.changes[id(node)] = self.holders[id(node)] = node
        self.record(node, node)
        for position, argument in enumerate(node.arguments):
            self.record(argument, argument)
            if position in positions:
                self.record_place(argument, self.evaluated(argument))

    def record(self, node, typed):
        if id(node) not in self.types:
            self.types[id(node)] = node, self.type_of(typed)

    def type_of(self, expression):
        while isinstance(expression, (A.CommaExpressionNode, A.AssignmentNode)):
            if isinstance(expression, A.AssignmentNode):
                expression = expression.target
            else:
                expression = expression.expressions[-1]
        declared = self.scope.node_type(expression)
        inferred = self.scope.infer(expression)
        if inferred is None and declared is None and _is_atomic(expression):
            # An atomic function returns the value that its memory had.
            memory = expression.arguments[0]
            declared, inferred = self.scope.node_type(memory), self.scope.infer(memory)
        name = call_name(expression)
        if inferred is None and declared is None and name in self.scope.structs:
            return A.NamedType(name)
        if (
            inferred is None
            and declared is None
            and isinstance(expression, A.FunctionCallNode)
        ):
            returned = self.scope.functions.get(name)
            if (
                isinstance(returned, A.MatrixType)
                or getattr(returned, "name", None) in self.scope.structs
            ):
                return returned
        if (
            inferred is None
            and declared is None
            and isinstance(expression, A.TernaryOpNode)
        ):
            return self.type_of(expression.true_expr)
        return declared if inferred is None else type_node(inferred)


class ValueStepSplitter(StatementSplitter):
    """Splits the statements that hold the changes ``found``, a :class:`ValueStepTypes` that ran.

    With :attr:`effects_first` a call that writes elements gets the values of its arguments with side effects from
    locals, for targets that copy the elements before the call evaluates its other arguments.
    """

    effects_first = False

    def __init__(self, program, found):
        super().__init__(program)
        self.found = found
        self.effects = LazyExpressionEffects(program)
        self.order = assignment_order(program)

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
                started = getattr(statement, "init", None)
                written = self.loop(statement, before)
                if started is not None and statement.init is None:
                    return [A.BlockNode(written)]
                return written
            holder = statement
            if isinstance(statement, (A.AssignmentNode, A.UnaryOpNode)):
                holder = expression_statement(statement)
            field = next(
                (field for kind, field in _EVALUATED if isinstance(holder, kind)), None
            )
            if field is None or not self.holds(getattr(holder, field, None)):
                return None
            expression = getattr(holder, field)
            if (
                isinstance(holder, A.VariableNode)
                and id(expression) in self.found.calls
            ):
                call_node, after = self.arguments(expression, before)
                if not before and not after:
                    return None
                set_child(holder, field, None, call_node)
                return [*before, holder, *after]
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
        if isinstance(loop, A.ForNode):
            before.extend(self.started(loop))
        tested_last = isinstance(loop, A.DoWhileNode)
        changes = self.holds(loop.condition)
        if any(map(self.splits, header_parts(getattr(loop, "update", None)))) or (
            changes and tested_last and _continues(loop.body)
        ):
            return [*before, *self.repeated_first(loop)]
        if changes:
            inner, test = _statements(loop.body), self.test(loop)
            _set_loop(loop, [*inner, *test] if tested_last else [*test, *inner])
            return [*before, loop]
        return [*before, loop] if before else None

    def splits(self, part):
        """Whether ``part`` of a loop's header needs statements: it is no plain ``b.count++`` or ``b.count = 1``."""
        if isinstance(part, A.VariableNode):
            return self.holds(part.initial_value)
        if id(part) in self.found.changes and id(part) not in self.found.calls:
            return any(self.holds(inner) for inner in child_values(part))
        return self.holds(part)

    def started(self, loop):
        """The statements in front of ``loop`` that start it, where its initializer holds a change."""
        parts = header_parts(loop.init)
        if not any(map(self.splits, parts)):
            return []
        before = []
        if len(parts) == 1 and isinstance(parts[0], A.VariableNode):
            first = self.value(parts[0].initial_value, before)
            set_child(parts[0], "initial_value", None, first)
            return before
        for part in parts:
            if not isinstance(part, A.VariableNode):
                part = expression_statement(self.statement(part, before))
            elif self.holds(part.initial_value):
                first = self.value(part.initial_value, before)
                set_child(part, "initial_value", None, first)
            before.append(part)
        loop.init = None
        return before

    def test(self, loop):
        """The statements that leave ``loop`` when its condition is false."""
        if loop.condition is None:
            return []
        test = []
        condition = self.value(loop.condition, test)
        leave = A.IfNode(A.UnaryOpNode("!", condition), A.BlockNode([A.BreakNode()]))
        return [*test, leave]

    def repeated_first(self, loop):
        """``loop`` with its update, and the test of a ``do`` loop, at the start of every pass but the first.

        A ``continue`` leads there as well, which a place at the end of the body would miss.
        """
        first = self.local("first_pass", A.PrimitiveType("bool"), _bool(True))
        repeated = []
        for part in header_parts(getattr(loop, "update", None)):
            repeated.append(expression_statement(self.statement(part, repeated)))
        if isinstance(loop, A.ForNode):
            loop.update = None
        test = self.test(loop)
        if isinstance(loop, A.DoWhileNode):
            repeated, test = [*repeated, *test], []
        entered = A.IfNode(
            A.IdentifierNode(first.name),
            A.BlockNode([_store(first.name, _bool(False))]),
            A.BlockNode(repeated),
        )
        _set_loop(loop, [entered, *test, *_statements(loop.body)])
        return [first, loop]

    def statement(self, node, before):
        """``node``, whose own value is not used, with the changes inside it moved to ``before``."""
        if isinstance(node, A.CommaExpressionNode):
            *first, last = node.expressions
            for part in first:
                before.append(expression_statement(self.statement(part, before)))
            return self.statement(last, before)
        if isinstance(node, A.AssignmentNode):
            if id(node.value) in self.found.calls and not self.holds(node.target):
                return self.assigned_call(node, before)
            target, value = self.sides(node, before)
            return _with(node, {("target", None): target, ("value", None): value})
        if id(node) in self.found.calls:
            made, after = self.arguments(node, before)
            return self.last(made, after, before)
        if id(node) in self.found.changes:
            return _with(node, {("operand", None): self.place(node.operand, before)})
        return self.value(node, before)

    def assigned_call(self, node, before):
        """The assignment ``node`` of the result of a call that writes elements, as a statement of its own."""
        called = node.value
        if node.operator == "=" and isinstance(node.target, A.IdentifierNode):
            made, after = self.arguments(called, before)
            return self.last(_with(node, {("value", None): made}), after, before)
        target, value = self.sides(node, before)
        return _with(node, {("target", None): target, ("value", None): value})

    @staticmethod
    def last(expression, after, before):
        """``expression`` followed by the statements ``after``: all but the last statement are added to ``before``."""
        if not after:
            return expression
        before.extend([expression_statement(expression), *after[:-1]])
        return after[-1].expression

    def sides(self, node, before):
        """The target and the value of the assignment ``node``, evaluated in the order of the source language."""
        target, value = node.target, node.value
        # Most languages read the old value of ``a += v`` after ``v``.
        read_first = node.operator != "=" and self.reads_first(target)
        if self.order.target_first or read_first:
            if self.holds(value) and self.disturbs(value, target, whole=read_first):
                raise _Unordered
        if self.order.target_first:
            target = self.place(target, before)
            return target, self.value(value, before)
        disturbed = self.holds(target) and self.conflict(target, value)
        value = self.value(value, before)
        if disturbed:
            kept = self.local("operand", self.type_of(node.value), value)
            before.append(kept)
            value = A.IdentifierNode(kept.name)
        return self.place(target, before), value

    def reads_first(self, target):
        """Whether ``target += value`` reads the old value of ``target`` before ``value``."""
        return self.order.read_first or (
            self.order.swizzle_read_first
            and _is_swizzle(str(getattr(target, "member", "")))
        )

    def disturbs(self, later, earlier, whole):
        """Whether moving the changes in ``later`` in front of ``earlier`` could change either; of the target of a
        plain assignment only the indices are read."""
        if whole:
            return self.conflict(later, earlier)
        return any(self.conflict(later, index) for index in indices(earlier))

    # Expressions ------------------------------------------------------------------------------

    def place(self, node, before):
        """The place ``node`` with the changes in its indices moved to ``before``."""
        if not self.holds(node):
            return node
        if isinstance(node, A.ArrayAccessNode):
            if id(node) in self.found.accesses:
                return self.fixed_place(node, [], before)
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
        if isinstance(node, A.ArrayAccessNode) and place_path(node)[0] is not None:
            # An element is read after its index is evaluated.
            return self.place(node, before)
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

    def arguments(self, node, before):
        """``(call, after)``: the call ``node``, which writes elements, and the statements that store what it wrote
        into locals."""
        places = {
            id(node.arguments[position]): None
            for position in self.found.calls[id(node)]
        }
        after = []
        return self.operands(node, before, places, after), after

    def fixed_place(self, place, later, before):
        """``place`` with indices that keep their value: from what is evaluated after them, the other subscripts and the
        expressions ``later``."""
        written = {}
        subscripts = self.found.subscripts[id(place)][1]
        following = [*(access.index_expr for access in subscripts), *later]
        for access in subscripts:
            index = self.value(following.pop(0), before)
            if id(access.index_expr) in self.found.kept_indices or any(
                self.conflict(other, access.index_expr) for other in following
            ):
                kept = self.local("index", self.type_of(access.index_expr), index)
                before.append(kept)
                index = A.IdentifierNode(kept.name, annotations={_KEPT_INDEX: True})
            written[id(access)] = index
        return _reindexed(place, written)

    def operands(self, node, before, places=None, after=None):
        """``node`` with its operands evaluated from the left to the right.

        ``places`` has the ``id`` of the arguments that ``node`` writes. One that a later operand changes becomes a
        local, which ``after`` stores back.
        """
        effects_first = self.effects_first and places is not None
        places = places or {}
        written, earlier = {}, []
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if not isinstance(child, A.ASTNode) or isinstance(child, A.TypeNode):
                continue
            effects = (
                effects_first and id(child) not in places and self.has_effects(child)
            )
            if effects or self.holds(child):
                for index, (other, original) in enumerate(earlier):
                    if original is not None and self.conflict(child, original):
                        if id(original) in places:
                            place = places[id(original)]
                            kept = self.local("argument", self.type_of(original), place)
                            before.append(kept)
                            reads = A.IdentifierNode(kept.name)
                            after.append(
                                expression_statement(
                                    A.AssignmentNode(clone(place), reads)
                                )
                            )
                            written[other] = A.IdentifierNode(kept.name)
                            earlier[index] = other, None
                            continue
                        kept = self.local(
                            "operand",
                            self.type_of(original),
                            written.get(other, original),
                        )
                        before.append(kept)
                        written[other] = A.IdentifierNode(kept.name)
                        earlier[index] = other, None
            if id(child) in places:
                places[id(child)] = self.fixed_place(child, [node], before)
                written[slot] = places[id(child)]
            elif effects or self.holds(child):
                value = self.value(child, before)
                effects = effects or id(child) in self.found.kept_indices
                if effects and not isinstance(value, A.IdentifierNode):
                    kept = self.local("operand", self.type_of(child), value)
                    before.append(kept)
                    value = A.IdentifierNode(kept.name)
                written[slot] = value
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
        if id(node) in self.found.calls:
            made, after = self.arguments(node, before)
            kept = self.local("returned_value", declared, made)
            before.extend([kept, *after])
            return A.IdentifierNode(kept.name)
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

    def has_effects(self, node):
        return has_effects(node, self.effects)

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
            and (
                id(node) in self.found.calls
                or call_name(node) in self.effects.effects.groups
            )
            for node in subtree(later)
        ):
            return True
        return _paths_conflict(later, earlier) or _paths_conflict(earlier, later)


def _statements(body):
    if isinstance(body, A.BlockNode):
        return list(body.statements)
    return [] if body is None else [body]


def _set_loop(loop, statements):
    """Give ``loop``, which leaves by a ``break`` now, its new body."""
    always = None if isinstance(loop, A.ForNode) else _bool(True)
    set_child(loop, "condition", None, always)
    set_child(loop, "body", None, A.BlockNode(statements))


def _bool(value):
    return A.LiteralNode(value, A.PrimitiveType("bool"))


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
        for place in map(changed_place, subtree(changed))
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
        pending.extend(indices(node))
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


def indices(place):
    """The expressions that index something in ``place``."""
    return [access.index_expr for access in _subscripts(place)]


def _subscripts(place):
    found = []
    while True:
        if isinstance(place, A.ArrayAccessNode):
            found.insert(0, place)
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        elif isinstance(place, A.SwizzleNode):
            place = place.vector_expr
        else:
            return found


def _reindexed(place, written):
    """``place`` with the indices ``written``, by the ``id`` of the subscript that has them."""
    if not written:
        return place
    children = {}
    for field in ("array_expr", "object_expr", "vector_expr"):
        if hasattr(place, field):
            children[field, None] = _reindexed(getattr(place, field), written)
    if id(place) in written:
        children["index_expr", None] = written.pop(id(place))
    return _with(place, children)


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
