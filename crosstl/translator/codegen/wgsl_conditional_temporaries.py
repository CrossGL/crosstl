"""Conditionals inside larger expressions that WGSL ``select`` cannot express.

``select`` takes scalars and vectors only and evaluates both of its value arguments (WGSL section 17.3). A
conditional that picks a structure, an array or a matrix, or one whose branch has a side effect, is therefore an
``if``/``else`` statement in WGSL. Where such a conditional is a whole statement value, the statement is written in
each branch (``wgsl_composite_conditionals``, ``wgsl_conditional_effects``). Anywhere else it is assigned to a
temporary before the statement, which then reads the temporary::

    y = 1 + (c ? bump() : 0);        var t: i32;
                                     if (c) { t = bump(); } else { t = 0; }
                                     y = 1 + t;

The right operand of ``&&`` and ``||`` is evaluated only when the left one does not decide the result, so ``a && b``
with such a conditional, an assignment or an increment in ``b`` is lowered as ``a ? b : false``, and ``a || b`` as
``a ? true : b``. A loop condition is tested by an ``if`` at the top of the body, or in the ``continuing`` block of a
``do``-``while``.

Operands are evaluated from left to right in the source. When the temporary's statements or an operand before them
have side effects, the values of the operands before it are saved first.
"""

from __future__ import annotations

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
    ExpressionStatementNode,
    ForNode,
    FunctionCallNode,
    IdentifierNode,
    IfNode,
    LambdaNode,
    LiteralNode,
    LoopNode,
    MemberAccessNode,
    PrimitiveType,
    ReturnNode,
    SwitchNode,
    SwizzleNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    WaveOpNode,
    WhileNode,
    iter_ast_child_nodes,
)
from ..refusals import WGSLRefusal
from .type_query_memo import scoped_type_query
from .wgsl_conditional_effects import parameter_writes_caller
from .wgsl_loop_continuing import as_statement, for_header_items
from .wgsl_value_side_effects import (
    SHORT_CIRCUIT_OPERATORS,
    contains_value_side_effect,
    replaced,
)

__all__ = ["WGSLConditionalTemporariesMixin"]

CHOSEN_VALUE_PREFIX = "_crosstl_chosen_"
# The fields that hold the operands of each expression, in evaluation order.
_OPERAND_FIELDS = {
    ArrayAccessNode: ("array_expr", "index_expr"),
    ArrayLiteralNode: ("elements",),
    AssignmentNode: ("target", "value"),
    BinaryOpNode: ("left", "right"),
    CastNode: ("expression",),
    CommaExpressionNode: ("expressions",),
    ConstructorNode: ("arguments",),
    WaveOpNode: ("arguments",),
    FunctionCallNode: ("arguments",),
    MemberAccessNode: ("object_expr",),
    SwizzleNode: ("vector_expr",),
    TernaryOpNode: ("condition",),
    UnaryOpNode: ("operand",),
}
# The fields that hold the value of each statement.
_VALUE_FIELDS = {
    ExpressionStatementNode: "expression",
    ReturnNode: "value",
    SwitchNode: "expression",
    VariableNode: "initial_value",
}


class WGSLConditionalTemporariesMixin:
    """Statement lowering for conditionals inside expressions; see the module docstring."""

    def branching_conditional(self, expr):
        """``expr`` as the conditional that only ``if``/``else`` can evaluate, or None when it is not one."""
        conditional = self.matrix_select_as_ternary(expr)
        if isinstance(conditional, TernaryOpNode):
            branches = (conditional.true_expr, conditional.false_expr)
            if self.effectful_branches(conditional) or any(
                not self.is_select_operand_type(self.expression_type(branch))
                or self.needs_branching(branch)
                for branch in branches
            ):
                return conditional
            return None
        if (
            isinstance(expr, BinaryOpNode)
            and expr.operator in SHORT_CIRCUIT_OPERATORS
            and (
                contains_value_side_effect(expr.right)
                or self.needs_branching(expr.right)
            )
        ):
            if expr.operator == "&&":
                return TernaryOpNode(expr.left, expr.right, _boolean(False))
            return TernaryOpNode(expr.left, _boolean(True), expr.right)
        return None

    @scoped_type_query
    def needs_branching(self, value):
        """Whether ``value`` or an expression in it is a conditional that only ``if``/``else`` can evaluate."""
        stack, seen = list(iter_ast_child_nodes(value)), set()
        while stack:
            node = stack.pop()
            if id(node) in seen or isinstance(node, LambdaNode):
                continue
            seen.add(id(node))
            if (
                isinstance(node, (TernaryOpNode, BinaryOpNode, FunctionCallNode))
                and self.branching_conditional(node) is not None
            ):
                return True
            stack.extend(node.child_nodes())
        return False

    def lower_branching_conditionals(self, stmt):
        """The statements that replace ``stmt`` when an expression of it needs ``if``/``else``, or None."""
        if isinstance(stmt, IfNode):
            return self._lower_if_condition(stmt)
        if isinstance(stmt, WhileNode):
            if not self.needs_branching(stmt.condition):
                return None
            return [LoopNode(self._guarded_body(stmt))]
        if isinstance(stmt, ForNode):
            return self._lower_for_header(stmt)
        if isinstance(stmt, AssignmentNode):
            stmt = ExpressionStatementNode(stmt)
        field = _VALUE_FIELDS.get(type(stmt))
        if field is None:
            return None
        value = getattr(stmt, field, None)
        if value is None or not self.needs_branching(value):
            return None
        if not self._reads_declared_name(stmt):
            whole = self.lower_effectful_ternary(stmt) or self.lower_composite_ternary(
                stmt
            )
            if whole is not None:
                return whole
        prelude = []
        value = self.hoist_branching(value, prelude)
        return [*prelude, replaced(stmt, **{field: value})]

    @staticmethod
    def _reads_declared_name(stmt):
        return isinstance(stmt, VariableNode) and any(
            isinstance(node, IdentifierNode) and node.name == stmt.name
            for node in stmt.initial_value.walk()
        )

    @staticmethod
    def _guarded_body(loop):
        """The body of ``loop`` behind the test of its condition."""
        guard = IfNode(UnaryOpNode("!", loop.condition), BlockNode([BreakNode()]))
        return BlockNode([guard, *([] if loop.body is None else [loop.body])])

    def _lower_if_condition(self, stmt):
        prelude = []
        condition = stmt.condition
        if self.needs_branching(condition):
            condition = self.hoist_branching(condition, prelude)
        else_branch = self._separate_else_if(stmt.else_branch)
        if condition is stmt.condition and else_branch is stmt.else_branch:
            return None
        return [*prelude, replaced(stmt, condition=condition, else_branch=else_branch)]

    def _separate_else_if(self, else_branch):
        """Move an ``else if`` whose condition needs statements into a block of its own."""
        if not isinstance(else_branch, IfNode):
            return else_branch
        if self.needs_branching(else_branch.condition):
            return BlockNode([else_branch])
        nested = self._separate_else_if(else_branch.else_branch)
        if nested is else_branch.else_branch:
            return else_branch
        return replaced(else_branch, else_branch=nested)

    def _lower_for_header(self, stmt):
        if stmt.condition is not None and self.needs_branching(stmt.condition):
            stmt = replaced(stmt, condition=None, body=self._guarded_body(stmt))
            return self._lower_for_header(stmt) or [stmt]
        items = for_header_items(stmt.init)
        if any(self.needs_branching(item) for item in items):
            loop = replaced(stmt, init=None)
            return [BlockNode([*(as_statement(item) for item in items), loop])]
        return None

    def hoist_branching(self, expr, prelude):
        """``expr`` with each conditional that needs ``if``/``else`` replaced by a temporary set in ``prelude``."""
        if expr is None or not self.needs_branching(expr):
            return expr
        conditional = self.branching_conditional(expr)
        if conditional is not None:
            return self._chosen_value(conditional, prelude)
        fields = _OPERAND_FIELDS.get(type(expr))
        if fields is None:
            raise WGSLRefusal(
                "WGSL target cannot lower a conditional that needs if/else inside "
                f"{type(expr).__name__}"
            )
        operands = []
        for field in fields:
            value = getattr(expr, field)
            several = isinstance(value, (list, tuple))
            operands.append((field, several, list(value) if several else [value]))
        flat = [operand for _, _, values in operands for operand in values]
        if not any(self.needs_branching(operand) for operand in flat):
            raise WGSLRefusal(
                "WGSL target cannot lower a conditional that needs if/else in this "
                f"position of {type(expr).__name__}"
            )
        flat = self._hoist_operands(expr, flat, prelude)
        lowered, start = {}, 0
        for field, several, values in operands:
            part = flat[start : start + len(values)]
            start += len(values)
            lowered[field] = part if several else part[0]
        return replaced(expr, **lowered)

    def _hoist_operands(self, expr, operands, prelude):
        lowered = []
        saved = 0
        for operand in operands:
            if not self.needs_branching(operand):
                lowered.append(operand)
                continue
            effectful = self.expression_has_side_effect(operand)
            for index in range(saved, len(lowered)):
                if effectful or self.expression_has_side_effect(lowered[index]):
                    lowered[index] = self._saved_operand(
                        expr, index, lowered[index], prelude
                    )
            saved = len(lowered)
            lowered.append(self.hoist_branching(operand, prelude))
        return lowered

    def _saved_operand(self, expr, index, operand, prelude):
        """The value of an operand that is evaluated before the statements of a later one."""
        if isinstance(operand, LiteralNode):
            return operand
        written = isinstance(expr, (AssignmentNode, ArrayAccessNode)) and index == 0
        if isinstance(expr, FunctionCallNode):
            name = self.expression_name(expr.function)
            function = self.resolve_function_overload(name, expr.arguments)
            parameters = list(getattr(function, "parameters", None) or [])
            if function is None:
                # An atomic function gets the address of its memory.
                written = index == 0 and str(name).startswith("atomic")
            else:
                written = index < len(parameters) and parameter_writes_caller(
                    parameters[index]
                )
        operand_type = self.expression_type(operand)
        if written or (
            operand_type is not None
            and (
                self.is_opaque_resource_type(operand_type)
                or self.structured_buffer_element_type(operand_type) is not None
            )
        ):
            # A place or a resource, which is not read here.
            if self.expression_has_side_effect(operand):
                raise WGSLRefusal(
                    "WGSL target cannot order a side effect inside an assigned, indexed or "
                    "inout operand before a conditional that needs if/else"
                )
            return operand
        if isinstance(expr, CommaExpressionNode):
            prelude.append(ExpressionStatementNode(operand))
            return LiteralNode(0, PrimitiveType("int"))
        name = self._next_chosen_value_name()
        prelude.append(VariableNode(name, operand_type, operand, is_mutable=False))
        return IdentifierNode(name)

    def _chosen_value(self, conditional, prelude):
        value_type = next(
            (
                found
                for found in map(
                    self.expression_type,
                    (conditional, conditional.true_expr, conditional.false_expr),
                )
                if found is not None
            ),
            None,
        )
        if value_type is None or self.is_opaque_resource_type(value_type):
            raise WGSLRefusal(
                "WGSL target cannot lower a conditional that needs if/else: its value "
                + ("has no known type" if value_type is None else "is a resource")
            )
        condition = self.hoist_branching(conditional.condition, prelude)
        name = self._next_chosen_value_name()
        prelude.append(VariableNode(name, value_type, None, is_mutable=True))
        prelude.append(
            IfNode(
                condition,
                BlockNode(
                    [AssignmentNode(IdentifierNode(name), conditional.true_expr)]
                ),
                BlockNode(
                    [AssignmentNode(IdentifierNode(name), conditional.false_expr)]
                ),
            )
        )
        return IdentifierNode(name)

    def _next_chosen_value_name(self):
        index = getattr(self, "_chosen_value_count", 0)
        self._chosen_value_count = index + 1
        return f"{CHOSEN_VALUE_PREFIX}{index}"


def _boolean(value):
    return LiteralNode(value, PrimitiveType("bool"))
