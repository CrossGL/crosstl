"""Statements of the OpenCL C emitter.

CrossGL's statements are C's: blocks, declarations, ``if``, ``for``, ``while``, ``do``-``while``, ``switch`` with
C's fall-through, ``break``, ``continue`` and ``return``. A local array is initialized from an array constructor
with a brace list, the only array value C has; any other array value, and every statement this emitter does not
know, is refused.
"""

from __future__ import annotations

from .. import ast as A
from .opencl_expressions import Symbol, call_name
from .opencl_names import cl_name
from .opencl_refusals import refuse
from .opencl_types import convert_type, declaration

__all__ = ["OpenCLStatementMixin", "strip_parentheses"]

_INDENT = "    "


def strip_parentheses(text: str) -> str:
    """``text`` without one pair of parentheses that encloses all of it."""
    if not (text.startswith("(") and text.endswith(")")):
        return text
    depth = 0
    for position, character in enumerate(text):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0 and position != len(text) - 1:
                return text
    return text[1:-1]


class OpenCLStatementMixin:
    """Renders CrossGL statements as OpenCL C lines."""

    def block_lines(self, statements, level, scoped=True):
        if scoped:
            self.push_scope()
        lines = []
        for statement in statements or []:
            lines.extend(self.statement(statement, level))
        if scoped:
            self.pop_scope()
        return lines

    def statement(self, node, level):
        handler = getattr(self, f"_stmt_{type(node).__name__}", None)
        if handler is None:
            refuse(f"statement: {type(node).__name__} has no OpenCL C lowering")
        return handler(node, level)

    def _body(self, node, level):
        if isinstance(node, A.BlockNode):
            return self.block_lines(node.statements, level)
        self.push_scope()
        lines = self.statement(node, level)
        self.pop_scope()
        return lines

    def _stmt_BlockNode(self, node, level):
        pad = _INDENT * level
        return [f"{pad}{{", *self.block_lines(node.statements, level + 1), f"{pad}}}"]

    def _stmt_ExpressionStatementNode(self, node, level):
        if isinstance(node.expression, A.AssignmentNode):
            return self._stmt_AssignmentNode(node.expression, level)
        text, _t = self.expression(node.expression)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_AssignmentNode(self, node, level):
        text, _t = self.assignment(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_FunctionCallNode(self, node, level):
        text, _t = self.expression(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_UnaryOpNode(self, node, level):
        text, _t = self.expression(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_VariableNode(self, node, level):
        return [f"{_INDENT * level}{self.local_declaration(node)};"]

    def local_declaration(self, node):
        qualifiers = set(getattr(node, "qualifiers", None) or [])
        unknown = qualifiers - {"const"}
        if unknown:
            refuse(
                f"declaration: the local '{node.name}' is {' '.join(sorted(unknown))}, which OpenCL C has no "
                "lowering for inside a function"
            )
        if getattr(node, "attributes", None):
            refuse(f"declaration: the local '{node.name}' has attributes")
        t = convert_type(node.var_type, self.structs, self.constant_values)
        if t.kind in ("void", "pointer"):
            refuse(f"declaration: the local '{node.name}' has type {t.kind}")
        self.note_declared(t)
        name = cl_name(node.name)
        initial = node.initial_value
        text = declaration(t, name)
        if "const" in qualifiers or not getattr(node, "is_mutable", True):
            text = f"const {text}"
        if initial is not None:
            text = f"{text} = {self.initializer(initial, t)}"
        self.declare(node.name, Symbol(name, t))
        return text

    def initializer(self, node, t):
        """The initializer of a declaration of type ``t``: a brace list for an array."""
        if (
            t.kind in ("array", "struct")
            and isinstance(node, A.ArrayLiteralNode)
            and not node.elements
        ):
            return "{0}"
        if t.kind != "array":
            return self.typed(node, t)
        if isinstance(node, A.ArrayLiteralNode):
            elements = list(node.elements or [])
        elif isinstance(node, A.FunctionCallNode) and call_name(node).endswith("]"):
            elements = list(node.arguments or [])
        else:
            refuse(
                "declaration: an array is initialized from an array value, which C cannot copy"
            )
        if len(elements) != t.size:
            refuse(
                f"declaration: {len(elements)} initializers for an array of {t.size}"
            )
        return "{" + ", ".join(self.initializer(e, t.element) for e in elements) + "}"

    def _stmt_IfNode(self, node, level):
        pad = _INDENT * level
        condition, ct = self.expression(node.condition)
        lines = [f"{pad}if ({strip_parentheses(self._truth(condition, ct))}) {{"]
        lines.extend(self._body(node.then_branch, level + 1))
        else_branch = node.else_branch
        if else_branch is not None:
            if isinstance(else_branch, A.IfNode):
                nested = self._stmt_IfNode(else_branch, level)
                lines.append(f"{pad}}} else {nested[0].lstrip()}")
                lines.extend(nested[1:])
                return lines
            lines.append(f"{pad}}} else {{")
            lines.extend(self._body(else_branch, level + 1))
        lines.append(f"{pad}}}")
        return lines

    def _stmt_ForNode(self, node, level):
        pad = _INDENT * level
        self.push_scope()
        init = ""
        if isinstance(node.init, A.VariableNode):
            init = self.local_declaration(node.init)
        elif node.init is not None:
            expression = getattr(node.init, "expression", node.init)
            init = strip_parentheses(self.expression(expression)[0])
        condition = ""
        if node.condition is not None:
            text, ct = self.expression(node.condition)
            condition = strip_parentheses(self._truth(text, ct))
        update = ""
        if node.update is not None:
            expression = getattr(node.update, "expression", node.update)
            update = strip_parentheses(self.expression(expression)[0])
        lines = [f"{pad}for ({init}; {condition}; {update}) {{"]
        lines.extend(self._body(node.body, level + 1))
        lines.append(f"{pad}}}")
        self.pop_scope()
        return lines

    def _stmt_WhileNode(self, node, level):
        pad = _INDENT * level
        text, ct = self.expression(node.condition)
        lines = [f"{pad}while ({strip_parentheses(self._truth(text, ct))}) {{"]
        lines.extend(self._body(node.body, level + 1))
        lines.append(f"{pad}}}")
        return lines

    def _stmt_DoWhileNode(self, node, level):
        pad = _INDENT * level
        lines = [f"{pad}do {{"]
        lines.extend(self._body(node.body, level + 1))
        text, ct = self.expression(node.condition)
        lines.append(f"{pad}}} while ({strip_parentheses(self._truth(text, ct))});")
        return lines

    def _stmt_SwitchNode(self, node, level):
        pad = _INDENT * level
        text, t = self.expression(node.expression)
        if not (t.is_scalar and t.is_integer):
            refuse("statement: switch on a value that is not an integer scalar")
        lines = [f"{pad}switch ({strip_parentheses(text)}) {{"]
        self.push_scope()
        for case in node.cases or []:
            value = getattr(case, "value", None)
            if value is None:
                lines.append(f"{pad}default:")
            else:
                constant = self.constant_int(value)
                if constant is None:
                    case_text, _ = self.expression(value)
                    lines.append(f"{pad}case {case_text}:")
                else:
                    lines.append(f"{pad}case {self.typed(value, t)}:")
            lines.extend(self._case_lines(case.statements, level + 1))
        if node.default_case is not None:
            lines.append(f"{pad}default:")
            statements = getattr(node.default_case, "statements", None)
            if statements is None:
                statements = [node.default_case]
            lines.extend(self._case_lines(statements, level + 1))
        self.pop_scope()
        lines.append(f"{pad}}}")
        return lines

    def _case_lines(self, statements, level):
        pad = _INDENT * level
        lines = [f"{pad}{{"]
        lines.extend(self.block_lines(statements, level + 1))
        lines.append(f"{pad}}}")
        return lines

    def _stmt_ReturnNode(self, node, level):
        pad = _INDENT * level
        if node.value is None:
            if self.return_type.kind != "void":
                refuse(
                    "statement: return without a value from a function that returns one"
                )
            return [f"{pad}return;"]
        if self.return_type.kind == "void":
            refuse("statement: return with a value from a void function")
        return [
            f"{pad}return {strip_parentheses(self.typed(node.value, self.return_type))};"
        ]

    def _stmt_BreakNode(self, node, level):
        return [f"{_INDENT * level}break;"]

    def _stmt_ContinueNode(self, node, level):
        return [f"{_INDENT * level}continue;"]
