"""Atomic operations that run in front of the statement that uses their result, for HLSL and Slang.

GLSL's ``atomicAdd`` and Metal's ``atomic_fetch_add_explicit`` return the value the memory held, anywhere in an
expression. HLSL and Slang write ``InterlockedAdd(place, value, original)``, a statement. Their generators put it in
front of a declaration, an assignment or the condition of an ``if`` that takes the value itself or calculates with it,
Slang's in front of a call too. :func:`run_atomics_ahead` gives the other places a statement of their own::

    list[atomicAdd(count, 1)] = item;    uint original = atomicAdd(count, 1); list[original] = item;
    for (uint k = atomicAdd(n, 1); ...)  { uint k = atomicAdd(n, 1); for (; ...) }
    while (atomicAdd(n, 1) < 4) { ... }  while (true) { if (!(atomicAdd(n, 1) < 4)) { break; } ... }

The languages leave the order of the operands of a statement open (C++14 [intro.execution], GLSL 4.60 section 5.9). An
atomic that does not always run, in a branch of ``?:`` or behind ``&&``, moves into an ``if``::

    bool b = i < 4 && atomicAdd(n, 1) < 4;    bool chosen = i < 4; if (chosen) { chosen = atomicAdd(n, 1) < 4; } ...

One on a GLSL buffer block stays in its index, since the generators update its elements with functions that return the
value.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .hub_types import TypeScope, call_name, iter_functions
from .match_values import type_node
from .rewrite import (
    child_slot_list,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)
from .scoped_walk import ScopedWalker, program_stages
from .statement_split import StatementSplitter, subtree

__all__ = ["run_atomics_ahead"]

_TARGETS = frozenset({"directx", "slang"})
_SCALARS = frozenset({"bool", "int", "uint", "float"})
_ANY_ATOMIC = re.compile(r"(?:atomic|imageAtomic)[A-Z]\w*")
_SHORT_CIRCUITS = frozenset({"&&", "||", "and", "or"})
_ATOMIC = re.compile(
    r"atomic(?:Add|Sub|Min|Max|And|Or|Xor|Exchange|CompSwap|CompareExchange|Load)"
)
# The expression that a statement evaluates once, before anything it contains runs.
_EVALUATED = (
    (A.ReturnNode, "value"),
    (A.IfNode, "condition"),
    (A.SwitchNode, "expression"),
    (A.VariableNode, "initial_value"),
    (A.ExpressionStatementNode, "expression"),
)


def run_atomics_ahead(program, target) -> int:
    """Move the atomics of ``program`` that ``target`` has no statement for; returns how many statements changed."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if not any(_is_atomic(node) for node in subtree(program)):
        return 0
    atomics = _Atomics(program)
    atomics.run_program()
    return _Splitter(program, atomics, target).run() if atomics.found else 0


def _is_atomic(node):
    return (
        isinstance(node, A.FunctionCallNode)
        and bool(node.arguments)
        and _ANY_ATOMIC.fullmatch(call_name(node) or "") is not None
    )


def _root(place):
    while True:
        if isinstance(place, A.ArrayAccessNode):
            place = place.array_expr
        elif isinstance(place, A.MemberAccessNode):
            place = place.object_expr
        else:
            return place.name if isinstance(place, A.IdentifierNode) else None


def _true():
    return A.LiteralNode(True, A.PrimitiveType("bool"))


class ConditionalAtomicError(TranslationDiagnostic):
    """An atomic operation that runs under a condition, in an expression whose type is not known."""

    def __init__(self, target):
        super().__init__(
            "an atomic operation in a branch of ?: needs the type of the whole expression to become a statement",
            target=target,
            code=f"{CODE_PREFIX}conditional-atomic-unsupported",
        )


class _AtomicScope(TypeScope):
    """Types that know what an atomic operation returns."""

    def _infer_call(self, expr):
        name = call_name(expr) or ""
        if name not in self.functions and expr.arguments:
            if _ATOMIC.fullmatch(name):
                return self.infer(expr.arguments[0])
            if _ANY_ATOMIC.fullmatch(name):
                return self.infer(expr.arguments[-1])
        return super()._infer_call(expr)


class _Atomics(ScopedWalker):
    """Finds the atomic operations, the types of what they change, and the types of the ``?:`` expressions."""

    scope_type = _AtomicScope

    def __init__(self, program):
        super().__init__(program)
        self.types = {}
        self.choices = {}
        self.found = set()
        variables = list(program.global_variables or [])
        for stage in program_stages(program):
            variables += getattr(stage, "local_variables", None) or []
        self.blocks = {
            variable.name
            for variable in variables
            for attribute in getattr(variable, "attributes", None) or []
            if str(getattr(attribute, "name", "")).lower() == "glsl_buffer_block"
        }

    def visit(self, node):
        if isinstance(node, A.TernaryOpNode):
            self.choices[id(node)] = self.scope.infer(node)
        if not _is_atomic(node):
            return
        self.found.add(id(node))
        if (
            _ATOMIC.fullmatch(call_name(node))
            and _root(node.arguments[0]) not in self.blocks
        ):
            found = self.scope.infer(node.arguments[0])
            if found is not None:
                self.types[id(node)] = found


def _is_conditional(node):
    return isinstance(node, A.TernaryOpNode) or (
        isinstance(node, A.BinaryOpNode) and node.op in _SHORT_CIRCUITS
    )


def _is_conversion(node):
    return isinstance(node, A.FunctionCallNode) and call_name(node) in _SCALARS


def _slots_that_run(node):
    """The child slots of an expression that evaluating it always evaluates."""
    if _is_conditional(node):
        always = "condition" if isinstance(node, A.TernaryOpNode) else "left"
        return [slot for slot in child_slot_list(node) if slot[0] == always]
    if isinstance(
        node, (A.LambdaNode, A.MatchNode, A.BlockNode, A.CommaExpressionNode)
    ):
        return []
    return child_slot_list(node)


def _continues(body):
    """Whether the end of a loop's body may not be reached before its next pass, or cannot take a statement."""
    return not isinstance(body, A.BlockNode) or any(
        isinstance(node, A.ContinueNode) for node in subtree(body)
    )


def _store(name, value):
    return A.ExpressionStatementNode(A.AssignmentNode(A.IdentifierNode(name), value))


class _Splitter(StatementSplitter):
    def __init__(self, program, atomics, target):
        super().__init__(program)
        self.types = atomics.types
        self.choices = atomics.choices
        self.is_slang = target == "slang"
        # Slang's generator runs every atomic in front of the statement, whether or not its value is asked for.
        self.found = atomics.found if self.is_slang else self.types
        self.pure_functions = pure_user_function_names(iter_functions(program))

    def uses_atomic(self, node):
        return node is not None and any(id(n) in self.found for n in subtree(node))

    def written(self, statement):
        """``statement`` as the statements it becomes."""
        return self.parts(statement) or [statement]

    def parts(self, statement):
        if isinstance(statement, A.ForNode):
            return self.loop_parts(statement)
        if isinstance(statement, A.WhileNode):
            if self.uses_atomic(statement.condition):
                self.test_inside(statement)
            return None
        if isinstance(statement, A.DoWhileNode):
            if self.uses_atomic(statement.condition):
                self.end_inside(statement)
            return None
        before = []
        assignment = getattr(statement, "expression", statement)
        if isinstance(assignment, A.AssignmentNode):
            self.move(assignment, "target", None, before)
            self.move_operands(assignment, "value", None, before)
        elif isinstance(getattr(statement, "var_type", None), A.PointerType):
            # The generators may write the place where they read the pointer.
            self.move(statement, "initial_value", None, before)
        else:
            for kind, field in _EVALUATED:
                if isinstance(statement, kind):
                    self.move_operands(statement, field, None, before)
        return [*before, statement] if before else None

    def loop_parts(self, loop):
        if self.uses_atomic(loop.condition):
            self.test_inside(loop)
        if self.uses_atomic(loop.update) and not _continues(loop.body):
            update = A.ExpressionStatementNode(loop.update)
            loop.body.statements.extend(self.written(update))
            loop.update = None
        first = loop.init
        if isinstance(first, list) or not self.uses_atomic(first):
            return None
        loop.init = None
        if not isinstance(first, (A.VariableNode, A.ExpressionStatementNode)):
            first = A.ExpressionStatementNode(first)
        return [A.BlockNode([*self.written(first), loop])]

    def ending(self, loop):
        """The statements that leave ``loop`` when its condition does not hold."""
        ends = A.UnaryOpNode("!", loop.condition)
        return self.written(A.IfNode(ends, A.BlockNode([A.BreakNode()])))

    def test_inside(self, loop):
        """Test the condition of ``loop`` in its body, where a statement can stand before the test."""
        body = loop.body
        inner = body.statements if isinstance(body, A.BlockNode) else [body]
        loop.body = A.BlockNode([*self.ending(loop), *inner])
        is_while = isinstance(loop, A.WhileNode)
        loop.condition = _true() if is_while else None

    def end_inside(self, loop):
        """Test the condition of a ``do`` loop as the last statement of its body."""
        if _continues(loop.body):
            return
        loop.body.statements.extend(self.ending(loop))
        loop.condition = _true()

    def move_operands(self, parent, field, key, before):
        """Move the atomics of one slot but those that the generator reaches itself."""
        node = get_child(parent, field, key)
        if not isinstance(node, A.ASTNode):
            return
        if self.is_slang:
            if self.has_choice(node):
                self.choose(parent, field, key, before)
                return
            for slot in _slots_that_run(node):
                self.move_operands(node, *slot, before)
            return
        is_step = isinstance(node, A.UnaryOpNode) and node.op in ("++", "--")
        calculates = isinstance(node, (A.BinaryOpNode, A.UnaryOpNode))
        if calculates and not is_step or _is_conversion(node):
            for slot in _slots_that_run(node):
                self.move_operands(node, *slot, before)
        elif isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_store":
            # The assignment of its last argument to an element.
            *place, value = _slots_that_run(node)
            for slot in place:
                self.move(node, *slot, before)
            self.move_operands(node, *value, before)
        elif id(node) not in self.types and not isinstance(node, A.TernaryOpNode):
            for slot in _slots_that_run(node):
                self.move(node, *slot, before)

    def move(self, parent, field, key, before):
        """Put the atomics under one slot into ``before``, those in the operands of others first."""
        node = get_child(parent, field, key)
        if not isinstance(node, A.ASTNode):
            return
        if self.has_choice(node):
            self.choose(parent, field, key, before)
            return
        for slot in _slots_that_run(node):
            self.move(node, *slot, before)
        if id(node) not in self.types or not all(
            is_pure(argument, self.pure_functions) for argument in node.arguments
        ):
            return
        kept = self.local("atomic_original", type_node(self.types[id(node)]), node)
        before.append(kept)
        set_child(parent, field, key, A.IdentifierNode(kept.name))

    def has_choice(self, node):
        """Whether ``node`` decides if an atomic runs."""
        if not _is_conditional(node):
            return False
        always = _slots_that_run(node)
        return any(
            self.uses_atomic(get_child(node, *slot))
            for slot in child_slot_list(node)
            if slot not in always
        )

    def choose(self, parent, field, key, before):
        """Write the conditional expression in one slot as an ``if``."""
        node = get_child(parent, field, key)
        if isinstance(node, A.TernaryOpNode):
            found = self.choices.get(id(node))
            if found is None:
                raise ConditionalAtomicError("slang" if self.is_slang else "directx")
            kept = self.local("chosen", type_node(found), None)
            test, first, second = node.condition, node.true_expr, node.false_expr
        else:
            kept = self.local("chosen", A.PrimitiveType("bool"), node.left)
            test, first, second = A.IdentifierNode(kept.name), node.right, None
            if node.op in ("||", "or"):
                test = A.UnaryOpNode("!", test)
        branches = [
            (
                None
                if value is None
                else A.BlockNode(self.written(_store(kept.name, value)))
            )
            for value in (first, second)
        ]
        before.extend(self.written(kept))
        before.extend(self.written(A.IfNode(test, *branches)))
        set_child(parent, field, key, A.IdentifierNode(kept.name))
