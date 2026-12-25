"""Operators of CrossGL that evaluate their operands in order or only sometimes, with operands that need statements.

Mojo writes an assignment, an increment and a call with ``out`` arguments as statements, so the ones inside an
expression go to the *prelude*, the lines before its statement. Such a line always runs, but C runs the right operand
of ``&&`` and ``||`` and the operands of ``?:`` only when the left operand or condition says so. An operand with a
prelude therefore moves into an ``if``::

    var __cgl_sequenced_0: Bool = n[0] > 0
    if __cgl_sequenced_0:
        a += 1
        __cgl_sequenced_0 = a > 1

A comma expression writes every operand but the last one to the prelude.
"""

from __future__ import annotations

from ..ast import ExpressionStatementNode
from ..refusals import MojoRefusal
from ..semantics.rewrite import is_pure
from .comma_expressions import refuse_comma_expression

__all__ = ["MojoSequencedExpressionMixin"]


class MojoSequencedExpressionMixin:
    """Sequencing members of ``MojoCodeGen.generate_expression``."""

    def generate_mojo_comma_expression(self, expr, target_type, target_context):
        """``(a, b)``: ``a`` in the prelude, and ``b`` as the value."""
        operands = list(expr.expressions or ())
        if len(operands) < 2 or not self.expression_prelude_stack:
            return refuse_comma_expression("Mojo", expr)
        context = self.expression_prelude_stack[-1]
        for operand in operands[:-1]:
            if not is_pure(operand):
                statement = ExpressionStatementNode(operand)
                context["lines"].append(
                    self.generate_statement(statement, context["indent"])
                )
        return self.generate_expression(operands[-1], target_type, target_context)

    def generate_mojo_short_circuit(self, expr, op):
        """``a and b`` whose ``b`` has a prelude, or ``None``."""
        if op not in ("and", "or") or not self._conditional_prelude(expr, [expr.right]):
            return None
        context = self.expression_prelude_stack[-1]
        indent = context["indent"]
        name = self._sequenced_name()
        left = self.generate_expression(expr.left)
        prelude, right = self.generate_expression_with_prelude(expr.right, indent + 1)
        space = "    " * indent
        condition = name if op == "and" else f"not {name}"
        context["lines"].append(
            f"{space}var {name}: Bool = {left}\n{space}if {condition}:\n{prelude}{space}    {name} = {right}\n"
        )
        return name

    def generate_mojo_conditional_statement(self, expr, condition, target_type):
        """``c ? a : b`` with a prelude in ``a`` or ``b``, or ``None``; ``condition`` is the text of ``c``."""
        branches = [expr.true_expr, expr.false_expr]
        if not self._conditional_prelude(expr, branches):
            return None
        result_type = self.expression_result_type(expr) or target_type
        if result_type is None:
            raise MojoRefusal(
                "Mojo conditional expression: an operand with side effects needs a variable for the result, "
                "whose type is unknown"
            )
        context = self.expression_prelude_stack[-1]
        indent = context["indent"]
        space = "    " * indent
        name = self._sequenced_name()
        code = f"{space}var {name}: {self.map_type(result_type)}\n"
        for keyword, branch in zip((f"if {condition}:", "else:"), branches):
            prelude, value = self.generate_expression_with_prelude(
                branch, indent + 1, result_type, "conditional expression"
            )
            code += f"{space}{keyword}\n{prelude}{space}    {name} = {value}\n"
        context["lines"].append(code)
        return name

    def _conditional_prelude(self, expr, operands):
        """Whether one of ``operands``, which ``expr`` evaluates conditionally, writes lines to a prelude."""
        if not self.expression_prelude_stack or all(map(is_pure, operands)):
            return False
        # An operator is tried once, so that nested ones do not double the work at every level.
        tried = self.mojo_sequenced_operators
        if id(expr) not in tried:
            indent = self.expression_prelude_stack[-1]["indent"]
            found = any(
                self.generate_expression_with_prelude(operand, indent)[0]
                for operand in operands
            )
            tried[id(expr)] = (found, expr)
        return tried[id(expr)][0]

    def _sequenced_name(self):
        name = f"__cgl_sequenced_{self.mojo_sequenced_count}"
        self.mojo_sequenced_count += 1
        return name
