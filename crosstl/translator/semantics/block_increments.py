"""``++``, ``--`` and loop updates of buffer block elements, for the targets that hold a block as bytes.

HLSL, Slang and Metal output read an element of a GLSL buffer block from its byte offset and store it there, so the
element is a value and ``block.count++`` names nothing to step. :func:`split_block_increments` writes the read and the
store out:

* a statement ``b.n++;`` and a loop's update become ``b.n += 1``;
* ``b.items[b.n++] = v;`` becomes ``uint prior = b.n; b.n = prior + 1; b.items[prior] = v;``, as :mod:`.value_steps` does
  for every step and assignment inside an expression.

Two more forms need the types that this pass knows:

* a step of a matrix stores ``m + 1.0``, and Metal output stores ``b.m += s`` as ``b.m = b.m + s``: MSL adds no number
  to a matrix, and the generators write out the componentwise operator but not its compound form on a block;
* a loop whose update stores a matrix, or in Metal output a vector, into a block takes several statements for it. The
  loop then runs the update at the start of every pass but the first and tests its condition after it.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import INT32
from .match_values import type_node
from .rewrite import clone, is_pure
from .scoped_walk import program_stages
from .statement_split import expression_statement, subtree
from .value_steps import STEPS, ValueStepSplitter, ValueStepTypes

__all__ = ["split_block_increments"]

TARGETS = frozenset(
    {"directx", "hlsl", "dx11", "dx12", "d3d11", "d3d12", "slang", "metal"}
)
_FIRST = "first_pass"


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
    if not steps.changes:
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


class _Steps(ValueStepTypes):
    """Finds the steps of block elements and the assignments to them, with the types of the elements."""

    def __init__(self, program, blocks):
        super().__init__(program)
        self.blocks = blocks
        self.steps = {}
        self.stores = {}
        self.matrices = set()
        # The maps name nodes by ``id``, which stays theirs while they are kept.
        self.kept = []

    def is_buffer(self, name, declared):
        return name in self.blocks and declared is self.blocks[name]

    def visit(self, node):
        super().visit(node)
        if id(node) not in self.changes:
            return
        if isinstance(node, A.AssignmentNode):
            place, found = node.target, self.stores
        else:
            place, found = node.operand, self.steps
        self.kept.append(node)
        found[id(node)] = self.scope.infer(place)
        if isinstance(self.scope.node_type(place), A.MatrixType):
            self.matrices.add(id(node))


class _Splitter(ValueStepSplitter):
    def __init__(self, program, steps, target):
        super().__init__(program, steps)
        self.steps = steps.steps
        self.stores = steps.stores
        self.matrices = steps.matrices
        self.kept = steps.kept
        self.target = target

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
        elif id(expression) in self.steps and is_pure(expression.operand):
            matrix = id(expression) in self.matrices
            operator, place = STEPS[expression.op] + "=", expression.operand
            store = A.AssignmentNode(place, _one(matrix), operator)
            self.stores[id(store)] = self.steps[id(expression)]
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

    def statement(self, node, before):
        changed = super().statement(node, before)
        if changed is not node:
            self.kept.append(changed)
            for found in (self.steps, self.stores):
                if id(node) in found:
                    found[id(changed)] = found[id(node)]
            if id(node) in self.matrices:
                self.matrices.add(id(changed))
        return changed

    def parts(self, statement):
        split = super().parts(statement)
        *before, last = split or [statement]
        if isinstance(last, A.ForNode) and self.several_stores(last.update):
            return [*before, self.updated_first(last)]
        alone = isinstance(last, A.ExpressionStatementNode)
        if alone and getattr(last, "is_tail_expression", False):
            return split
        if not alone and not isinstance(last, A.AssignmentNode):
            return split
        expression = last.expression if alone else last
        replaced = self.compound(expression)
        if replaced is expression:
            return split
        return [*before, expression_statement(replaced) if alone else replaced]


def _lanes(value_type):
    return None if value_type is None else value_type.lanes


def _one(matrix=False):
    if matrix:
        return A.LiteralNode(1.0, A.PrimitiveType("float"))
    return A.LiteralNode(1, type_node(INT32))


def _bool(value):
    return A.LiteralNode(value, A.PrimitiveType("bool"))
