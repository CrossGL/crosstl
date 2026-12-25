"""``++``, ``--`` and loop updates of buffer block elements, for the targets that hold a block as bytes.

HLSL, Slang and Metal output read an element of a GLSL buffer block from its byte offset and store it there, so the
element is a value and ``block.count++`` names nothing to step. :func:`split_block_increments` writes the read and the
store out:

* a statement ``b.n++;`` and a loop's update become ``b.n += 1``;
* ``b.items[b.n++] = v;`` becomes ``uint old = b.n; b.n = old + 1; b.items[old] = v;``, and ``--b.n`` inside a
  declaration, an assignment, a call, a ``return`` or the condition of an ``if`` or ``switch`` steps first in the same way.

Two more forms need the types that this pass knows:

* a step of a matrix stores ``m + 1.0``, and Metal output stores ``b.m += s`` as ``b.m = b.m + s``: MSL adds no number
  to a matrix, and the generators write out the componentwise operator but not its compound form on a block;
* a loop whose update stores a matrix, or in Metal output a vector, into a block takes several statements for it. The
  loop then runs the update at the start of every pass but the first and tests its condition after it.

The step moves to the front of its statement. It stays where it is when it would not always run (the right side of
``&&`` and ``||``, a branch of ``?:``), or when the rest of the statement could tell: it names the same member again,
calls a function with side effects or changes a variable of the operand. The generators refuse what stays.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import INT32, call_name, is_pure_callee, iter_functions
from .match_values import type_node
from .rewrite import (
    child_slot_list,
    clone,
    get_child,
    is_pure,
    pure_user_function_names,
    set_child,
)
from .scoped_walk import ScopedWalker, program_stages
from .statement_split import StatementSplitter, expression_statement, subtree

__all__ = ["split_block_increments"]

TARGETS = frozenset(
    {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang", "metal"}
)
_SWIZZLE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}")
_STEPS = {"++": "+", "--": "-"}
_VALUE, _FIRST = "stepped_value", "first_pass"
# The expression that a statement evaluates once, before anything it contains runs.
_EVALUATED = (
    (A.ReturnNode, "value"),
    (A.IfNode, "condition"),
    (A.SwitchNode, "expression"),
    (A.VariableNode, "initial_value"),
    (A.ExpressionStatementNode, "expression"),
)


def split_block_increments(program, target) -> int:
    """Write out the steps of buffer block elements for ``target``; returns how many statements changed."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    blocks = _block_types(program)
    if not blocks:
        return 0
    steps = _Steps(program, blocks)
    steps.run_program()
    if not steps.types and not steps.stores:
        return 0
    return _Splitter(program, steps, str(target).lower()).run()


def _block_types(program):
    """The buffer blocks of ``program``: their types by variable name."""
    declarations = list(getattr(program, "global_variables", None) or [])
    for stage in program_stages(program):
        declarations.extend(getattr(stage, "local_variables", None) or [])
    return {
        declaration.name: declaration.var_type
        for declaration in declarations
        if any(
            str(getattr(attribute, "name", "")).lower() == "glsl_buffer_block"
            for attribute in getattr(declaration, "attributes", None) or []
        )
    }


def _path(place):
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


def _may_overlap(first, second):
    """Whether two paths can name the same bytes, whatever their indices are."""
    if first[0] != second[0]:
        return False
    for left, right in zip(first[1], second[1]):
        if left != right:
            return bool(_SWIZZLE.fullmatch(left) and _SWIZZLE.fullmatch(right))
    return True


def _places(node, skipped):
    """The paths of the places that ``node`` names, outside the subtree ``skipped``."""
    pending = [node]
    while pending:
        node = pending.pop()
        if node is skipped or not isinstance(node, A.ASTNode):
            continue
        path = _path(node)
        if path[0] is None:
            pending.extend(get_child(node, *slot) for slot in child_slot_list(node))
            continue
        yield path
        while not isinstance(node, A.IdentifierNode):
            if isinstance(node, A.ArrayAccessNode):
                pending.append(node.index_expr)
                node = node.array_expr
            elif isinstance(node, A.MemberAccessNode):
                node = node.object_expr
            else:
                node = node.vector_expr


class _Steps(ScopedWalker):
    """Finds the steps of block elements and the assignments to them, with the types of the elements."""

    def __init__(self, program, blocks):
        super().__init__(program)
        self.blocks = blocks
        self.types = {}
        self.stores = {}
        self.matrices = set()
        # The maps name nodes by ``id``, which stays theirs while they are kept.
        self.kept = []

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            place, found = node.target, self.stores
        elif isinstance(node, A.UnaryOpNode) and node.op in _STEPS:
            place, found = node.operand, self.types
        else:
            return
        root, _ = _path(place)
        if root in self.blocks and self.scope.lookup(root) is self.blocks[root]:
            self.kept.append(node)
            found[id(node)] = self.scope.infer(place)
            if isinstance(self.scope.node_type(place), A.MatrixType):
                self.matrices.add(id(node))


def _slots_that_run(node):
    """The child slots of an expression that evaluating it always evaluates."""
    slots = child_slot_list(node)
    if isinstance(node, A.BinaryOpNode) and node.op in ("&&", "||", "and", "or"):
        return [slot for slot in slots if slot[0] == "left"]
    if isinstance(node, A.TernaryOpNode):
        return [slot for slot in slots if slot[0] == "condition"]
    if isinstance(node, (A.LambdaNode, A.MatchNode, A.BlockNode)):
        return []
    return slots


class _Splitter(StatementSplitter):
    def __init__(self, program, steps, target):
        super().__init__(program)
        self.types = steps.types
        self.stores = steps.stores
        self.matrices = steps.matrices
        self.kept = steps.kept
        self.target = target
        self.pure_functions = pure_user_function_names(iter_functions(program))

    def _visit(self, node):
        if isinstance(node, A.ForNode):
            node.update = self.compound(node.update)
        super()._visit(node)

    def compound(self, expression):
        """``expression``, a statement or a loop's update, with its own steps written as ``+= 1`` and ``-= 1``."""
        if isinstance(expression, A.ExpressionStatementNode):
            expression.expression = self.compound(expression.expression)
        elif isinstance(expression, A.CommaExpressionNode):
            expression.expressions = [
                self.compound(part) for part in expression.expressions
            ]
        elif id(expression) in self.types and is_pure(expression.operand):
            matrix = id(expression) in self.matrices
            operator, place = _STEPS[expression.op] + "=", expression.operand
            store = A.AssignmentNode(place, _one(matrix), operator)
            self.stores[id(store)] = self.types[id(expression)]
            if matrix:
                self.matrices.add(id(store))
            self.kept.append(store)
            return self.compound(store)
        elif (
            self.target == "metal"
            and id(expression) in self.matrices
            and isinstance(expression, A.AssignmentNode)
            and expression.operator in ("+=", "-=", "/=")
            and is_pure(expression.target)
        ):
            value = A.BinaryOpNode(
                clone(expression.target), expression.operator[0], expression.value
            )
            expression.value = expression.right = value
            expression.operator = "="
        return expression

    def several_stores(self, update):
        """Whether the generator writes ``update`` as more than one statement."""
        return any(
            id(node) in self.matrices
            or (self.target == "metal" and _lanes(self.stores[id(node)]) != 1)
            for node in subtree(update)
            if id(node) in self.stores
        )

    def updated_first(self, loop):
        """``loop`` with its update at the start of every pass but the first."""
        first = self.local(_FIRST, A.PrimitiveType("bool"), _bool(True))
        name = first.name
        update = loop.update
        updates = (
            update.expressions
            if isinstance(update, A.CommaExpressionNode)
            else [update]
        )
        body = [
            A.IfNode(
                A.IdentifierNode(name),
                A.BlockNode(
                    [
                        expression_statement(
                            A.AssignmentNode(A.IdentifierNode(name), _bool(False))
                        )
                    ]
                ),
                A.BlockNode(
                    [
                        (
                            part
                            if isinstance(part, A.ExpressionStatementNode)
                            else expression_statement(part)
                        )
                        for part in updates
                    ]
                ),
            )
        ]
        if loop.condition is not None:
            body.append(
                A.IfNode(
                    A.UnaryOpNode("!", loop.condition), A.BlockNode([A.BreakNode()])
                )
            )
        inner = loop.body
        body.extend(inner.statements if isinstance(inner, A.BlockNode) else [inner])
        loop.condition = loop.update = None
        loop.body = A.BlockNode(body)
        return A.BlockNode([first, loop])

    def parts(self, statement):
        if isinstance(statement, A.ForNode):
            if self.several_stores(statement.update):
                return [self.updated_first(statement)]
            return None
        if isinstance(statement, A.AssignmentNode):
            holder = expression_statement(statement)
        else:
            holder = statement
        field = next(
            (field for kind, field in _EVALUATED if isinstance(holder, kind)), None
        )
        if field is None:
            return None
        if isinstance(holder, A.ExpressionStatementNode):
            if getattr(holder, "is_tail_expression", False):
                return None
            replaced = self.compound(holder.expression)
            if replaced is not holder.expression and holder is not statement:
                return [replaced]
            if replaced is not holder.expression:
                return [expression_statement(replaced)]
        before = []
        while True:
            slot = self.movable(holder, field)
            if slot is None:
                break
            step = get_child(*slot)
            old = self.moved(step, before)
            set_child(*slot, old)
        return [*before, statement] if before else None

    def moved(self, step, before):
        """Add the statements that perform ``step`` to ``before``; returns the value of the expression."""
        operator, place = _STEPS[step.op], step.operand
        var_type = type_node(self.types[id(step)])
        value = clone(place)
        if not getattr(step, "is_postfix", False):
            value = A.BinaryOpNode(value, operator, _one())
        kept = self.local(_VALUE, var_type, value)
        stored = A.IdentifierNode(kept.name)
        if getattr(step, "is_postfix", False):
            stored = A.BinaryOpNode(stored, operator, _one())
        before.extend(
            [kept, expression_statement(A.AssignmentNode(clone(place), stored))]
        )
        return A.IdentifierNode(kept.name)

    def movable(self, holder, field):
        """The slot of a step that can run before the statement, or ``None``."""
        root = getattr(holder, field, None)
        pending = [(holder, field, None)] if isinstance(root, A.ASTNode) else []
        while pending:
            slot = pending.pop()
            node = get_child(*slot)
            if not isinstance(node, A.ASTNode):
                continue
            if self.types.get(id(node)) is not None and self.can_move(node, root):
                return slot
            pending.extend((node, *child) for child in _slots_that_run(node))
        return None

    def can_move(self, step, root):
        """Whether running ``step`` before the rest of ``root`` changes nothing that the rest reads or writes."""
        if not is_pure(step.operand):
            return False
        place = _path(step.operand)
        if any(_may_overlap(place, other) for other in _places(root, step)):
            return False
        indices = {
            node.name
            for node in subtree(step.operand)
            if isinstance(node, A.IdentifierNode)
        } - {place[0]}
        own = {id(node) for node in subtree(step)}
        for node in subtree(root):
            if id(node) in own:
                continue
            if isinstance(node, A.FunctionCallNode):
                name = call_name(node)
                if not (is_pure_callee(name) or name in self.pure_functions):
                    return False
            written = None
            if isinstance(node, A.AssignmentNode):
                written = node.target
            elif isinstance(node, A.UnaryOpNode) and node.op in _STEPS:
                written = node.operand
            if written is not None and _path(written)[0] in indices | {None}:
                return False
        return True


def _lanes(value_type):
    return None if value_type is None else value_type.lanes


def _one(matrix=False):
    if matrix:
        return A.LiteralNode(1.0, A.PrimitiveType("float"))
    return A.LiteralNode(1, type_node(INT32))


def _bool(value):
    return A.LiteralNode(value, A.PrimitiveType("bool"))
