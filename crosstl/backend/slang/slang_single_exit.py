"""A function body whose only exit is its end, as the backward mode of automatic differentiation needs it.

``return``, ``break`` and ``continue`` become boolean variables, and the statements behind them conditional ones. Every
loop becomes a :class:`Repeat` and every ``switch`` a chain of conditions::

    if (x < 0) return 0;        if (x < 0) { result = 0; }
    return x * x;               else       { result = x * x; }
"""

from __future__ import annotations

import copy

from .slang_object_nodes import ObjectProblem, reference
from .SlangAst import (
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    DoWhileNode,
    ForNode,
    IfNode,
    ReturnNode,
    SwitchNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)

__all__ = ["RESULT", "Repeat", "SingleExit", "statements_of"]

RESULT = "result"


class Repeat(ASTNode):
    """``while (condition) body`` that runs at most ``limit`` times."""

    def __init__(self, condition, body, limit):
        self.condition = condition
        self.body = body
        self.limit = limit


class _Exit:
    """One place statements can jump to, and the variable that says that they did."""

    def __init__(self, name):
        self.name = name
        self.is_read = False


def statements_of(body):
    if body is None:
        return []
    if isinstance(body, BlockNode):
        return list(body.statements)
    return list(body) if isinstance(body, list) else [body]


def negated(node):
    return UnaryOpNode("!", node)


class SingleExit:
    """Rewrites one body. ``fresh`` gives unused names, ``limit`` the most iterations of a loop."""

    def __init__(self, fresh, declare, limit):
        self.fresh = fresh
        self.declare = declare
        self.limit = limit
        self.returned = None
        self.breaks = []
        self.continues = []
        self.result = None
        self.unread = set()

    def function(self, body, kind):
        """The statements of the body; ``self.result`` names the variable that holds what it returns."""
        body = statements_of(body)
        self.returned = _Exit(self.fresh("returned"))
        if kind != "void":
            self.result = self.fresh(RESULT)
            self.declare(self.result, kind)
        made, _ = self.block(body)
        made = self.with_flag(self.returned, made)
        made = self.without_unread(made)
        if self.result is not None:
            made.insert(0, VariableNode(kind, self.result))
        return made

    def with_flag(self, target, statements):
        """``statements`` behind the declaration of the flag of ``target``, without it when nothing reads the flag."""
        if target.is_read:
            self.declare(target.name, "bool")
            return [
                AssignmentNode(VariableNode("bool", target.name), "false"),
                *statements,
            ]
        self.unread.add(target.name)
        return statements

    def without_unread(self, statements):
        kept = []
        for item in statements:
            if (
                isinstance(item, AssignmentNode)
                and getattr(item.left, "name", None) in self.unread
            ):
                continue
            if isinstance(item, IfNode):
                item.if_body = self.without_unread(item.if_body)
                item.else_body = self.without_unread(item.else_body or []) or None
                if not item.if_body:
                    if item.else_body is None:
                        continue
                    item.condition = negated(item.condition)
                    item.if_body, item.else_body = item.else_body, None
            elif isinstance(item, Repeat):
                item.body = self.without_unread(item.body)
            kept.append(item)
        return kept

    # ------------------------------------------------------------ statements

    def block(self, body):
        """``(statements, exits)``: ``exits`` maps each exit the statements may take to whether they always do."""
        made, exits = [], {}
        items = statements_of(body)
        for index, item in enumerate(items):
            statements, taken = self.statement(item)
            made.extend(statements)
            always = any(taken.values())
            for target, certain in taken.items():
                exits[target] = exits.get(target, False) or certain
            if always:
                break
            rest = items[index + 1 :]
            if not taken or not rest:
                continue
            following, after = self.block(rest)
            arm = self.arm_that_goes_on(statements, taken)
            if arm is not None:
                arm.extend(following)
            else:
                made.append(IfNode(self.none_taken(taken), following))
            for target in after:
                exits.setdefault(target, False)
            if any(after.values()):
                # What did not leave before leaves here.
                exits = dict.fromkeys(exits, True)
            break
        return made, exits

    def arm_that_goes_on(self, statements, taken):
        """The list of the arm of a trailing ``if`` that never exits when the other one always does."""
        node = statements[-1] if statements else None
        if not isinstance(node, IfNode) or getattr(node, "leaves", None) is None:
            return None
        if node.leaves:
            if node.else_body is None:
                node.else_body = []
            return node.else_body
        return node.if_body

    def none_taken(self, exits):
        made = None
        for target in exits:
            target.is_read = True
            test = negated(reference(target.name))
            made = test if made is None else BinaryOpNode(made, "&&", test)
        return made

    def leave(self, target, before=()):
        return [
            *before,
            AssignmentNode(reference(target.name), "true"),
        ], {target: True}

    def statement(self, node):
        if isinstance(node, ReturnNode):
            before = []
            if node.value is not None and self.result is not None:
                before = [AssignmentNode(reference(self.result), node.value)]
            elif node.value is not None:
                before = [node.value]
            return self.leave(self.returned, before)
        if isinstance(node, BreakNode):
            return self.leave(self.breaks[-1])
        if isinstance(node, ContinueNode):
            return self.leave(self.continues[-1])
        if isinstance(node, BlockNode):
            return self.block(node.statements)
        if isinstance(node, IfNode):
            return self.choice(node)
        if isinstance(node, SwitchNode):
            return self.switch(node)
        if isinstance(node, (ForNode, WhileNode, DoWhileNode)):
            return self.loop(node)
        if isinstance(node, list):
            return self.block(node)
        return [node], {}

    def choice(self, node):
        first, taken = self.block(node.if_body)
        second, other = self.block(node.else_body)
        made = IfNode(node.condition, first, second or None)
        leaves, others = any(taken.values()), any(other.values())
        if leaves and not other:
            made.leaves = True
        elif others and not taken:
            made.leaves = False
        exits = dict.fromkeys([*taken, *other], leaves and others)
        return [made], exits

    def switch(self, node):
        kept = self.fresh("selected")
        self.declare(kept, "int")
        target = _Exit(self.fresh("left"))
        self.breaks.append(target)
        cases = list(getattr(node, "ordered_cases", None) or node.cases)
        groups, labels, default = [], [], False
        for index, case in enumerate(cases):
            if case.value is None:
                default = True
            else:
                labels.append(case.value)
            if not statements_of(case.body):
                continue
            body = []
            for later in cases[index:]:
                # A case without a jump at its end runs on into the next one.
                body.extend(copy.deepcopy(statements_of(later.body)))
                if self.ends(body):
                    break
            groups.append((labels, default, body))
            labels, default = [], False
        fallback, exits, chain, certain = [], {}, [], True
        has_default = False
        for labels, default, body in groups:
            made, taken = self.block(body)
            for item, always in taken.items():
                if item is not target:
                    exits[item] = False
            certain = certain and any(
                always for item, always in taken.items() if item is not target
            )
            if default:
                has_default, fallback = True, made
            else:
                chain.append((labels, made))
        self.breaks.pop()
        made = fallback
        for labels, body in reversed(chain):
            condition = None
            for label in labels:
                test = BinaryOpNode(reference(kept), "==", label)
                condition = (
                    test if condition is None else BinaryOpNode(condition, "||", test)
                )
            made = [IfNode(condition, body, made or None)]
        if has_default and certain and exits:
            exits = dict.fromkeys(exits, True)
        made = [
            AssignmentNode(VariableNode("int", kept), node.expression),
            *made,
        ]
        return self.with_flag(target, made), exits

    def ends(self, body):
        last = body[-1] if body else None
        if isinstance(last, BlockNode):
            return self.ends(last.statements)
        if isinstance(last, IfNode):
            return self.ends(statements_of(last.if_body)) and self.ends(
                statements_of(last.else_body)
            )
        return isinstance(last, (BreakNode, ReturnNode, ContinueNode))

    def loop(self, node):
        limit = self.limit(node)
        if limit is None:
            raise ObjectProblem(
                "the derivative of a loop without '[MaxIters(n)]' or a constant number of iterations"
            )
        left, skipped = _Exit(self.fresh("left")), _Exit(self.fresh("skipped"))
        self.breaks.append(left)
        self.continues.append(skipped)
        body, taken = self.block(node.body)
        self.breaks.pop()
        self.continues.pop()
        body = self.with_flag(skipped, body)
        before, condition = [], getattr(node, "condition", None)
        ends = [item for item in taken if item is not skipped]
        if isinstance(node, ForNode):
            before = statements_of(node.init)
            update = statements_of(node.update)
            if ends and update:
                update = [IfNode(self.none_taken(ends), update)]
            body = [*body, *update]
        elif isinstance(node, DoWhileNode):
            first = self.fresh("first")
            self.declare(first, "bool")
            before = [AssignmentNode(VariableNode("bool", first), "true")]
            condition = BinaryOpNode(reference(first), "||", condition)
            body = [AssignmentNode(reference(first), "false"), *body]
        if ends:
            test = self.none_taken(ends)
            condition = (
                test if condition is None else BinaryOpNode(test, "&&", condition)
            )
        made = [*before, Repeat(condition, body, limit)]
        exits = {item: False for item in ends if item is not left}
        return self.with_flag(left, made), exits
