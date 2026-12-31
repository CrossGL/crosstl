"""Lower increments, decrements and assignments that are used as values, for WGSL.

WGSL has increment, decrement and assignment *statements* and no matching
expressions (WGSL sections 9.2 and 9.3). C-family sources use all three as
values: ``a[i++] = v``, ``int b = ++i``, ``x = y = 0``, ``while (n-- > 0)``.

``lower_value_side_effects`` rewrites one statement into a list of statements.
The side effects run first, in left-to-right order, and the rest of the
statement then reads the updated l-values, or a ``let`` copy of the prior value
for a postfix operator. An operand or argument that reads a variable which a later
one changes (``i + i++``, ``--k * 10 + k--``) is kept in a ``let`` first, because
compilers of the source languages evaluate from left to right. Conditional evaluation is not hoisted: ``wgsl_conditional_temporaries`` first
moves a side effect in the right operand of ``&&`` or ``||`` or in a ternary
branch into an ``if``, so that it does not run unconditionally. A ``for`` update with such side effects runs in the
``continuing`` block of a ``loop`` (``wgsl_loop_continuing``). So does a side effect whose
l-value calls a function, because the lowering evaluates that l-value twice.

WGSL has no comma operator either. A comma expression ``(a, b)`` is lowered the same way: ``a`` becomes a
statement in the prelude and ``b`` takes the comma's place. The operands and arguments before the comma expression
are evaluated before ``a``, so a ``let`` keeps their values. A discarded operand with no side effect and no call
is dropped. One with a side effect or a call in a conditional position raises ``ValueError``.

A ``while`` condition is lowered to ``loop { ...; if (!c) { break; } body }``
and a ``for`` condition to an empty condition with the same guard at the top of
the body, so the side effects still run once per test.
"""

from __future__ import annotations

import copy

from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    CastNode,
    CommaExpressionNode,
    ConstructorNode,
    DoWhileNode,
    ExpressionStatementNode,
    ForNode,
    FunctionCallNode,
    IdentifierNode,
    IfNode,
    LambdaNode,
    LiteralNode,
    LoopNode,
    MemberAccessNode,
    ReturnNode,
    SwitchNode,
    SwizzleNode,
    TernaryOpNode,
    TypeNode,
    UnaryOpNode,
    VariableNode,
    WaveOpNode,
    WhileNode,
    iter_ast_child_nodes,
)
from ..refusals import WGSLRefusal
from ..semantics.hub_types import call_name, type_from_name

INCREMENT_OPERATORS = ("++", "--")
SHORT_CIRCUIT_OPERATORS = ("&&", "||")
PRIOR_VALUE_PREFIX = "_crosstl_prior_"
# Node types an l-value may be built from when the lowering evaluates it twice.
REPEATABLE_NODE_TYPES = (
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    ArrayAccessNode,
    SwizzleNode,
    BinaryOpNode,
    UnaryOpNode,
    CastNode,
    TypeNode,
)


def is_increment(node):
    return isinstance(node, UnaryOpNode) and node.operator in INCREMENT_OPERATORS


def is_value_side_effect(node):
    return is_increment(node) or isinstance(node, AssignmentNode)


def contains_value_side_effect(value):
    """True when ``value`` or a descendant increments, decrements, assigns or is a comma expression.

    Nodes keep legacy alias fields, so the walk visits each node once.
    """
    stack = list(iter_ast_child_nodes(value))
    visited = set()
    while stack:
        node = stack.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        if is_value_side_effect(node) or isinstance(node, CommaExpressionNode):
            return True
        if not isinstance(node, LambdaNode):
            stack.extend(node.child_nodes())
    return False


def contains_comma(value):
    """Whether ``value`` is or contains a comma expression."""
    return any(isinstance(node, CommaExpressionNode) for node in value.walk())


def written_variable(node):
    """The name of the variable that the increment or assignment ``node`` changes, or ``None``."""
    target = node.operand if is_increment(node) else node.target
    while True:
        if isinstance(target, IdentifierNode):
            return target.name
        if isinstance(target, MemberAccessNode):
            target = target.object_expr
        elif isinstance(target, ArrayAccessNode):
            target = target.array_expr
        elif isinstance(target, SwizzleNode):
            target = target.vector_expr
        else:
            return None


def changes_value(later, earlier):
    """Whether evaluating ``later`` can change what ``earlier``, which the source evaluates first, reads."""
    if contains_comma(later):
        return True
    written = {
        written_variable(node) for node in later.walk() if is_value_side_effect(node)
    }
    if not written:
        return False
    read = {node.name for node in earlier.walk() if isinstance(node, IdentifierNode)}
    return bool(read) if None in written else not read.isdisjoint(written)


def statement_operand_side_effects(expr):
    """True when a statement-level expression has side effects in a value position."""
    if isinstance(expr, ExpressionStatementNode):
        expr = expr.expression
    if expr is None:
        return False
    if is_increment(expr):
        return contains_value_side_effect(expr.operand)
    if isinstance(expr, AssignmentNode):
        return contains_value_side_effect(expr.target) or contains_value_side_effect(
            expr.value
        )
    return contains_value_side_effect(expr)


def describe(node):
    if isinstance(node, IdentifierNode):
        return f"'{node.name}'"
    return type(node).__name__


def replaced(node, **fields):
    """A shallow copy of ``node`` with ``fields`` and their legacy aliases set."""
    aliases = {
        (AssignmentNode, "target"): "left",
        (AssignmentNode, "value"): "right",
        (FunctionCallNode, "arguments"): "args",
        (MemberAccessNode, "object_expr"): "object",
        (ArrayAccessNode, "array_expr"): "array",
        (ArrayAccessNode, "index_expr"): "index",
        (IfNode, "condition"): "if_condition",
        (IfNode, "else_branch"): "else_body",
    }
    result = copy.copy(node)
    for name, value in fields.items():
        setattr(result, name, value)
        alias = aliases.get((type(node), name))
        if alias is not None and hasattr(result, alias):
            setattr(result, alias, value)
    return result


class WGSLValueSideEffectsMixin:
    """Statement lowering for side effects used as values; see the module docstring."""

    # The names that the expressions of the program read and write, with those of the functions they call.
    expression_effects = None

    def runs_too_early(self, later, earlier):
        """Whether ``earlier``, which the source evaluates first, has to be kept before the changes in ``later`` run."""
        if changes_value(later, earlier):
            return True
        if self.expression_effects is None or not any(
            isinstance(node, FunctionCallNode)
            for operand in (later, earlier)
            for node in operand.walk()
        ):
            return False
        reads, writes = self.expression_effects.of(earlier)
        for change in later.walk():
            if is_value_side_effect(change):
                read, written = self.expression_effects.of(change)
                if written & (reads | writes) or read & writes:
                    return True
        return False

    def lower_value_side_effects(self, stmt):
        """The statements that replace ``stmt``, or None when it needs no lowering."""
        if isinstance(stmt, ExpressionStatementNode):
            if not statement_operand_side_effects(stmt.expression):
                return None
            prelude = []
            expression = self.lower_statement_expression(stmt.expression, prelude)
            if expression is None:
                return prelude
            return [*prelude, replaced(stmt, expression=expression)]
        if isinstance(stmt, AssignmentNode):
            if not statement_operand_side_effects(stmt):
                return None
            prelude = []
            assignment = self.lower_statement_expression(stmt, prelude)
            return [*prelude, assignment]
        if isinstance(stmt, VariableNode):
            return self.lower_value_field(stmt, "initial_value")
        if isinstance(stmt, ReturnNode):
            return self.lower_value_field(stmt, "value")
        if isinstance(stmt, SwitchNode):
            return self.lower_value_field(stmt, "expression")
        if isinstance(stmt, IfNode):
            return self.lower_if_statement(stmt)
        if isinstance(stmt, WhileNode):
            return self.lower_while_statement(stmt)
        if isinstance(stmt, ForNode):
            return self.lower_for_statement(stmt)
        if isinstance(stmt, DoWhileNode):
            return self.lower_do_while_statement(stmt)
        return None

    def lower_value_field(self, stmt, field_name):
        value = getattr(stmt, field_name, None)
        if not contains_value_side_effect(value):
            return None
        prelude = []
        lowered = self.hoist_value_side_effects(value, prelude)
        return [*prelude, replaced(stmt, **{field_name: lowered})]

    def lower_statement_expression(self, expr, prelude):
        """``expr`` at statement level, with side effects of its operands hoisted.

        Returns None when nothing observable remains once they are hoisted.
        """
        if is_increment(expr):
            operand = self.hoist_value_side_effects(expr.operand, prelude)
            return replaced(expr, operand=operand)
        if isinstance(expr, AssignmentNode):
            target = self.hoist_value_side_effects(expr.target, prelude)
            value = self.hoist_value_side_effects(expr.value, prelude)
            return replaced(expr, target=target, value=value)
        lowered = self.hoist_value_side_effects(expr, prelude)
        if not any(isinstance(node, FunctionCallNode) for node in lowered.walk()):
            # A pure read has no effect, and WGSL rejects it as a statement.
            return None
        return lowered

    def lower_if_statement(self, stmt):
        prelude = []
        condition = stmt.condition
        if contains_value_side_effect(condition):
            condition = self.hoist_value_side_effects(condition, prelude)
        else_branch = self.lower_else_if_chain(stmt.else_branch)
        if condition is stmt.condition and else_branch is stmt.else_branch:
            return None
        return [*prelude, replaced(stmt, condition=condition, else_branch=else_branch)]

    def lower_else_if_chain(self, else_branch):
        """Move an else-if whose condition has side effects into its own block.

        The nested ``if`` is then generated as a statement, so its side effects
        run only when the earlier conditions are false.
        """
        if not isinstance(else_branch, IfNode):
            return else_branch
        if contains_value_side_effect(else_branch.condition):
            return BlockNode([else_branch])
        nested = self.lower_else_if_chain(else_branch.else_branch)
        if nested is else_branch.else_branch:
            return else_branch
        return replaced(else_branch, else_branch=nested)

    def loop_guard(self, condition):
        """The statements that test a loop condition with side effects and break."""
        prelude = []
        condition = self.hoist_value_side_effects(condition, prelude)
        exit_test = UnaryOpNode("!", condition)
        return [*prelude, IfNode(exit_test, BlockNode([BreakNode()]))]

    def lower_while_statement(self, stmt):
        if not contains_value_side_effect(stmt.condition):
            return None
        body = BlockNode([*self.loop_guard(stmt.condition), stmt.body])
        return [LoopNode(body)]

    def lower_for_statement(self, stmt):
        if self.for_update_needs_continuing(stmt.update):
            return self.lower_for_to_continuing_loop(stmt)
        prelude = self.for_initializer_statements(stmt.init)
        if prelude is None:
            prelude, init = self.lower_for_initializer(stmt.init)
        else:
            init = None
        condition, body = stmt.condition, stmt.body
        if contains_value_side_effect(condition):
            body = BlockNode([*self.loop_guard(condition), body])
            condition = None
        if init is stmt.init and body is stmt.body:
            return None
        loop = replaced(stmt, init=init, condition=condition, body=body)
        if not prelude:
            return [loop]
        return [BlockNode([*prelude, loop])]

    def lower_for_initializer(self, init):
        prelude = []
        if isinstance(init, VariableNode):
            if not contains_value_side_effect(init.initial_value):
                return prelude, init
            value = self.hoist_value_side_effects(init.initial_value, prelude)
            return prelude, replaced(init, initial_value=value)
        if isinstance(init, ExpressionStatementNode):
            if not statement_operand_side_effects(init.expression):
                return prelude, init
            expression = self.lower_statement_expression(init.expression, prelude)
            if expression is None:
                return prelude, None
            return prelude, replaced(init, expression=expression)
        if init is not None and statement_operand_side_effects(init):
            return prelude, self.lower_statement_expression(init, prelude)
        return prelude, init

    def hoist_value_side_effects(self, expr, prelude, conditional=False):
        """``expr`` with its side effects appended to ``prelude`` as statements.

        ``conditional`` marks a position the source may skip, where hoisting
        would run the side effect unconditionally.
        """
        if expr is None or not contains_value_side_effect(expr):
            return expr
        if is_value_side_effect(expr) and conditional:
            raise WGSLRefusal(
                "WGSL target cannot lower an increment, decrement or assignment used "
                "as a value in the right operand of && or ||, or in a ternary branch; "
                "WGSL has no such expressions and hoisting it would run it "
                "unconditionally"
            )
        if is_increment(expr):
            return self.hoist_increment(expr, prelude)
        if isinstance(expr, AssignmentNode):
            return self.hoist_assignment(expr, prelude)
        if isinstance(expr, CommaExpressionNode):
            return self.hoist_comma_expression(expr, prelude, conditional)
        hoist = self.hoist_value_side_effects
        if isinstance(expr, BinaryOpNode):
            left = hoist(expr.left, prelude, conditional)
            right_conditional = conditional or expr.operator in SHORT_CIRCUIT_OPERATORS
            if not right_conditional and self.runs_too_early(expr.right, expr.left):
                left = self._saved_operand(expr, 0, left, prelude)
            right = hoist(expr.right, prelude, right_conditional)
            return replaced(expr, left=left, right=right)
        if isinstance(expr, TernaryOpNode):
            return replaced(
                expr,
                condition=hoist(expr.condition, prelude, conditional),
                true_expr=hoist(expr.true_expr, prelude, True),
                false_expr=hoist(expr.false_expr, prelude, True),
            )
        if isinstance(expr, UnaryOpNode):
            return replaced(expr, operand=hoist(expr.operand, prelude, conditional))
        if isinstance(expr, (FunctionCallNode, ConstructorNode, WaveOpNode)):
            if contains_value_side_effect(
                getattr(expr, "function", None)
            ) or contains_value_side_effect(getattr(expr, "named_arguments", None)):
                self.reject_unordered_side_effect(expr)
            arguments = self.hoist_in_order(expr, expr.arguments, prelude, conditional)
            return replaced(expr, arguments=arguments)
        if isinstance(expr, ArrayLiteralNode):
            elements = self.hoist_in_order(expr, expr.elements, prelude, conditional)
            return replaced(expr, elements=elements)
        if isinstance(expr, MemberAccessNode):
            return replaced(
                expr, object_expr=hoist(expr.object_expr, prelude, conditional)
            )
        if isinstance(expr, SwizzleNode):
            return replaced(
                expr, vector_expr=hoist(expr.vector_expr, prelude, conditional)
            )
        if isinstance(expr, ArrayAccessNode):
            array_expr = hoist(expr.array_expr, prelude, conditional)
            if not conditional:
                array_expr = self.kept_indices(array_expr, expr.index_expr, prelude)
            index_expr = hoist(expr.index_expr, prelude, conditional)
            return replaced(expr, array_expr=array_expr, index_expr=index_expr)
        if isinstance(expr, CastNode):
            return replaced(
                expr, expression=hoist(expr.expression, prelude, conditional)
            )
        self.reject_unordered_side_effect(expr)

    def hoist_in_order(self, expr, operands, prelude, conditional):
        """The ``operands`` of ``expr`` with their side effects in ``prelude``, and the values that these change kept."""
        lowered, saved = [], set()
        for operand in operands:
            for index, earlier in enumerate(operands[: len(lowered)]):
                if index in saved or conditional:
                    continue
                if self.runs_too_early(operand, earlier):
                    lowered[index] = self._saved_operand(
                        expr, index, lowered[index], prelude
                    )
                    saved.add(index)
            lowered.append(self.hoist_value_side_effects(operand, prelude, conditional))
        return lowered

    def kept_indices(self, place, later, prelude):
        """``place`` with the values of its indices from before the side effects in ``later``: ``grid[i][i++]``."""
        if isinstance(place, ArrayAccessNode):
            inner = self.kept_indices(place.array_expr, later, prelude)
            index = place.index_expr
            if self.runs_too_early(later, index):
                index = self._saved_operand(place, 1, index, prelude)
            return replaced(place, array_expr=inner, index_expr=index)
        if isinstance(place, MemberAccessNode):
            inner = self.kept_indices(place.object_expr, later, prelude)
            return replaced(place, object_expr=inner)
        return place

    def hoist_comma_expression(self, expr, prelude, conditional):
        """Run the discarded operands of ``(a, b)`` as statements and return the hoisted ``b``."""
        *discarded, result = expr.expressions
        for operand in discarded:
            effectful = contains_value_side_effect(operand) or any(
                isinstance(node, FunctionCallNode) for node in operand.walk()
            )
            if not effectful:
                continue
            if conditional:
                raise WGSLRefusal(
                    "WGSL target cannot lower a comma expression whose discarded operand has a side "
                    "effect or a call, in the right operand of && or ||, or in a ternary branch; WGSL "
                    "has no comma operator and hoisting the operand would run it unconditionally"
                )
            statement = self.lower_statement_expression(operand, prelude)
            if statement is not None:
                prelude.append(ExpressionStatementNode(statement))
        return self.hoist_value_side_effects(result, prelude, conditional)

    def reject_unordered_side_effect(self, expr):
        raise WGSLRefusal(
            "WGSL target cannot order an increment, decrement or assignment used as "
            f"a value inside {describe(expr)}"
        )

    def repeatable_lvalue(self, lvalue, context):
        """Check that ``lvalue`` may be evaluated twice without observable effect."""
        for node in lvalue.walk():
            if isinstance(node, REPEATABLE_NODE_TYPES) and not is_value_side_effect(
                node
            ):
                continue
            if (
                isinstance(node, FunctionCallNode)
                and type_from_name(call_name(node)) is not None
            ):
                continue  # a conversion such as uint(i)
            raise WGSLRefusal(
                f"WGSL target cannot lower {context} used as a value: its l-value "
                f"contains {describe(node)}, which the lowering would evaluate twice"
            )
        return lvalue

    def hoist_increment(self, expr, prelude):
        operand = self.hoist_value_side_effects(expr.operand, prelude)
        self.repeatable_lvalue(operand, f"'{expr.operator}'")
        update = ExpressionStatementNode(UnaryOpNode(expr.operator, operand))
        if not expr.is_postfix:
            prelude.append(update)
            return operand
        prior_name = self.next_prior_value_name()
        prelude.append(VariableNode(prior_name, None, operand, is_mutable=False))
        prelude.append(update)
        return IdentifierNode(prior_name)

    def hoist_assignment(self, expr, prelude):
        target = self.hoist_value_side_effects(expr.target, prelude)
        value = self.hoist_value_side_effects(expr.value, prelude)
        self.repeatable_lvalue(target, f"assignment '{expr.operator}'")
        prelude.append(
            ExpressionStatementNode(replaced(expr, target=target, value=value))
        )
        return target

    def next_prior_value_name(self):
        index = getattr(self, "_prior_value_count", 0)
        self._prior_value_count = index + 1
        return f"{PRIOR_VALUE_PREFIX}{index}"
