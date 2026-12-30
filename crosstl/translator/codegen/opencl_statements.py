"""Statements of the OpenCL C emitter.

CrossGL's statements are C's: blocks, declarations, ``if``, ``for``, ``while``, ``do``-``while``, ``switch`` with
C's fall-through, ``break``, ``continue`` and ``return``. A local array is initialized from an array constructor
with a brace list, the only array value C has; any other array value, and every statement this emitter does not
know, is refused.
"""

from __future__ import annotations

from dataclasses import replace

from .. import ast as A
from ..semantics.hub_types import type_from_name
from ..semantics.rewrite import is_pure
from ..semantics.sampler_states import is_sampler_constructor
from .opencl_aggregates import RESULT
from .opencl_barriers import join_image_barriers
from .opencl_expressions import Symbol, call_name
from .opencl_memory import ADDRESS_SPACES, WORKGROUP_QUALIFIERS
from .opencl_names import cl_name
from .opencl_refusals import refuse
from .opencl_types import convert_type, declaration, spell

__all__ = ["OpenCLStatementMixin", "strip_parentheses"]

_INDENT = "    "
# The longest array that an initializer copies element by element.
_COPIED_ELEMENTS = 256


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


def _is_pointer(type_node):
    return isinstance(type_node, A.PointerType) or (
        isinstance(type_node, A.NamedType) and type_node.name == "ptr"
    )


class OpenCLStatementMixin:
    """Renders CrossGL statements as OpenCL C lines."""

    def block_lines(self, statements, level, scoped=True):
        if scoped:
            self.push_scope()
        lines = []
        if self.read_write_images and statements:
            statements = join_image_barriers(self, statements)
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
        if node.operator == "=":
            target, t, _space = self.lvalue(node.target)
            if t.kind == "array":
                return self.array_value_lines(target, t, node.value, level)
        text, _t = self.assignment(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_FunctionCallNode(self, node, level):
        text, _t = self.expression(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_UnaryOpNode(self, node, level):
        text, _t = self.expression(node)
        return [f"{_INDENT * level}{strip_parentheses(text)};"]

    def _stmt_VariableNode(self, node, level):
        if WORKGROUP_QUALIFIERS & set(getattr(node, "qualifiers", None) or []) and (
            not _is_pointer(node.var_type)
        ):
            self.workgroup_local(node)
            return []
        array = self._copied_array(node)
        if array is not None:
            return self.array_declaration_lines(node, array, level)
        return [f"{_INDENT * level}{self.local_declaration(node)};"]

    def _copied_array(self, node):
        """The array type of a local whose value is an array other than a list of elements, or None."""
        initial = node.initial_value
        if initial is None or self.is_array_constructor(initial):
            return None
        if node.var_type is not None:
            t = convert_type(node.var_type, self.structs, self.constant_values)
            return t if t.kind == "array" else None
        called = self.returns_array(initial)
        if called is not None:
            return self.signatures[called][0]
        t = self.expression(initial)[1]
        return t if t.kind == "array" else None

    def local_declaration(self, node):
        qualifiers = set(getattr(node, "qualifiers", None) or [])
        unknown = (
            qualifiers - {"const", "mut", "thread", "precise"} - set(ADDRESS_SPACES)
        )
        if unknown:
            refuse(
                f"declaration: the local '{node.name}' is {' '.join(sorted(unknown))}, which OpenCL C has no "
                "lowering for inside a function"
            )
        attributes = getattr(node, "attributes", None)
        if attributes and any(a.name != "precise" or a.arguments for a in attributes):
            refuse(f"declaration: the local '{node.name}' has attributes")
        if attributes or "precise" in qualifiers:
            self.precise_local = True
        if is_sampler_constructor(node.initial_value):
            t = convert_type(node.var_type, self.structs, self.constant_values)
            self.declare(node.name, Symbol(cl_name(node.name), t))
            return self.fixed_sampler(node.name, node.initial_value, "const")[:-1]
        if node.var_type is None and node.initial_value is not None:
            # ``let x = ...`` has the type of its value.
            t = self.expression(node.initial_value)[1]
        else:
            t = convert_type(node.var_type, self.structs, self.constant_values)
        if t.kind == "pointer":
            t = self.pointer_local(node, t)
        elif qualifiers & set(ADDRESS_SPACES):
            refuse(
                f"declaration: the local '{node.name}' is in another address space, which only a pointer may name"
            )
        if t.kind in ("void", "pipe"):
            refuse(f"declaration: the local '{node.name}' has type {t.kind}")
        self.note_declared(t)
        name = cl_name(node.name)
        initial = node.initial_value
        text = declaration(t, name)
        fixed = "const" in qualifiers or not getattr(node, "is_mutable", True)
        if fixed and not t.const:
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
        if t.packed:
            return self._packed_initializer(node, t)
        if t.kind != "array":
            return self.typed(node, t)
        if isinstance(node, A.ArrayLiteralNode):
            elements = list(node.elements or [])
        elif isinstance(node, A.FunctionCallNode) and call_name(node).endswith("]"):
            elements = list(node.arguments or [])
        elif isinstance(t.size, int) and t.size <= _COPIED_ELEMENTS and is_pure(node):
            # C copies an array by its elements only.
            elements = [
                A.ArrayAccessNode(node, A.LiteralNode(index, A.PrimitiveType("int")))
                for index in range(t.size)
            ]
        else:
            refuse(
                "declaration: an array is initialized from an array value, which C cannot copy"
            )
        if not elements:
            return "{0}"
        if len(elements) > t.size:
            refuse(
                f"declaration: {len(elements)} initializers for an array of {t.size}"
            )
        return "{" + ", ".join(self.initializer(e, t.element) for e in elements) + "}"

    def _packed_initializer(self, node, t):
        """The value of a packed member: its scalars in braces, which a program constant may hold too."""
        plain = replace(t, packed=False)
        arguments = None
        if isinstance(node, A.FunctionCallNode):
            if type_from_name(call_name(node)) == plain.value:
                arguments = list(node.arguments or [])
        elif isinstance(node, A.ArrayLiteralNode):
            arguments = list(node.elements or [])
        if arguments:
            rendered = [self.expression(argument) for argument in arguments]
            if all(source.is_scalar for _, source in rendered):
                if len(arguments) == 1 and isinstance(arguments[0], A.LiteralNode):
                    rendered *= t.lanes
                if len(rendered) == t.lanes:
                    scalars = [self.converted(x, s, t.scalar()) for x, s in rendered]
                    return "{" + ", ".join(scalars) + "}"
        return self.typed(node, t)

    def _stmt_IfNode(self, node, level):
        pad = _INDENT * level
        condition = self.truth(node.condition)
        lines = [f"{pad}if ({strip_parentheses(condition)}) {{"]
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
        elif isinstance(node.init, list):
            init = self._loop_declarations(node.init)
        elif node.init is not None:
            expression = getattr(node.init, "expression", node.init)
            init = strip_parentheses(self.expression(expression)[0])
        condition = ""
        if node.condition is not None:
            text = self.truth(node.condition)
            condition = strip_parentheses(text)
        update = ""
        if node.update is not None:
            updates = node.update if isinstance(node.update, list) else [node.update]
            update = ", ".join(
                strip_parentheses(self.expression(getattr(item, "expression", item))[0])
                for item in updates
            )
        lines = [f"{pad}for ({init}; {condition}; {update}) {{"]
        lines.extend(self._body(node.body, level + 1))
        lines.append(f"{pad}}}")
        self.pop_scope()
        return lines

    def _loop_declarations(self, nodes):
        """``int a = 0, b = n``: the declarations of one loop, which share their base type in C."""
        if all(isinstance(node, A.VariableNode) for node in nodes):
            types = {
                spell(convert_type(n.var_type, self.structs, self.constant_values))
                for n in nodes
            }
            texts = [self.local_declaration(node) for node in nodes]
            if len(types) == 1:
                base = f"{types.pop()} "
                return ", ".join(
                    [texts[0], *(text.removeprefix(base) for text in texts[1:])]
                )
            refuse("statement: a loop that declares variables of different types")
        return ", ".join(
            strip_parentheses(self.expression(getattr(node, "expression", node))[0])
            for node in nodes
        )

    def _stmt_WhileNode(self, node, level):
        pad = _INDENT * level
        text = self.truth(node.condition)
        lines = [f"{pad}while ({strip_parentheses(text)}) {{"]
        lines.extend(self._body(node.body, level + 1))
        lines.append(f"{pad}}}")
        return lines

    def _stmt_DoWhileNode(self, node, level):
        pad = _INDENT * level
        lines = [f"{pad}do {{"]
        lines.extend(self._body(node.body, level + 1))
        text = self.truth(node.condition)
        lines.append(f"{pad}}} while ({strip_parentheses(text)});")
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
        if self.return_type.kind == "array":
            return [
                *self.array_value_lines(RESULT, self.return_type, node.value, level),
                f"{pad}return;",
            ]
        if self.return_type.kind == "void":
            refuse("statement: return with a value from a void function")
        return [
            f"{pad}return {strip_parentheses(self.typed(node.value, self.return_type))};"
        ]

    def _stmt_BreakNode(self, node, level):
        return [f"{_INDENT * level}break;"]

    def _stmt_ContinueNode(self, node, level):
        return [f"{_INDENT * level}continue;"]
