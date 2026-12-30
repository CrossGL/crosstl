"""Statements and control flow in the HIP to CrossGL converter."""

from contextlib import contextmanager

from ...assignment_operands import grouped_operand


class HipStatementMixin:
    """Statement members of ``HipToCrossGLConverter``."""

    def visit_ReturnNode(self, node):
        if hasattr(node, "value") and node.value:
            target_type = self.return_type_by_node_id.get(id(node))
            if target_type is not None:
                self.validate_record_value_against_target(
                    node.value, target_type, "return statement", copy_semantics=True
                )
            value = self.visit(node.value)
            self.emit(f"return {value};")
        else:
            self.emit("return;")

    def visit_BreakNode(self, node):
        self.emit("break;")

    def visit_ContinueNode(self, node):
        self.emit("continue;")

    @contextmanager
    def body_scope(self):
        """The names declared inside end with it: variables, constants, enumerators and type aliases.

        What a statement inside finds out about an outer variable, such as a device property that it no longer
        holds, still counts behind it.
        """
        self.variable_type_scopes.append({})
        self.integer_constants.push()
        self.push_vector1_name_scope()
        self.push_identifier_name_scope()
        self.push_type_alias_scope()
        try:
            yield
        finally:
            self.pop_type_alias_scope()
            self.pop_identifier_name_scope()
            self.pop_vector1_name_scope()
            self.integer_constants.pop()
            self.variable_type_scopes.pop()

    def emit_scoped_body(self, body):
        """Write the statements of a block, a branch or a loop."""
        self.indent_level += 1
        try:
            with self.body_scope():
                if isinstance(body, list):
                    for stmt in body:
                        self.emit_statement(stmt)
                elif body:
                    self.emit_statement(body)
        finally:
            self.indent_level -= 1

    def visit_BlockNode(self, node):
        """A nested ``{ ... }`` stays a CrossGL block, with its own variable and name scopes."""
        self.emit("{")
        self.push_variable_type_scope()
        self.push_identifier_name_scope()
        try:
            self.emit_scoped_body(node.statements)
        finally:
            self.pop_identifier_name_scope()
            self.pop_variable_type_scope()
        self.emit("}")
        return ""

    def visit_IfNode(self, node):
        self.validate_record_scalar_context(node.condition, "if condition")
        condition = self.visit(node.condition)
        self.emit(f"if ({condition}) {{")

        self.emit_scoped_body(getattr(node, "if_body", None))

        if hasattr(node, "else_body") and node.else_body:
            self.emit("} else {")
            self.emit_scoped_body(node.else_body)

        self.emit("}")

    def visit_ForNode(self, node):
        with self.body_scope():
            self.emit_for(node)

    def emit_for(self, node):
        init_node = node.init if hasattr(node, "init") else None
        scoped_init = isinstance(init_node, list)
        if scoped_init:
            self.emit("{")
            self.indent_level += 1
            for stmt in init_node:
                self.emit_statement(stmt)
            init = ""
        else:
            init = self.format_statement_fragment(init_node)
        if hasattr(node, "condition") and node.condition:
            self.validate_record_scalar_context(node.condition, "for condition")
        condition = (
            self.visit(node.condition)
            if hasattr(node, "condition") and node.condition
            else ""
        )
        update = self.format_statement_fragment(
            node.update if hasattr(node, "update") else None
        )

        self.emit(f"{node.loop_attribute}for ({init}; {condition}; {update}) {{")

        self.emit_scoped_body(getattr(node, "body", None))

        self.emit("}")
        if scoped_init:
            self.indent_level -= 1
            self.emit("}")

    def visit_RangeForNode(self, node):
        iterable = self.visit(node.iterable)
        with self.body_scope():
            self.register_variable_type(
                node.name,
                self.convert_hip_variable_type_to_crossgl(node.vtype, node.name),
            )
            self.register_vector1_name(node.name, node.vtype)
            name = self.register_identifier_name(node.name)
            self.emit(f"{node.loop_attribute}for {name} in {iterable} {{")
            self.emit_scoped_body(getattr(node, "body", None))

        self.emit("}")

    def visit_WhileNode(self, node):
        self.validate_record_scalar_context(node.condition, "while condition")
        condition = self.visit(node.condition)
        self.emit(f"{node.loop_attribute}while ({condition}) {{")

        self.emit_scoped_body(getattr(node, "body", None))

        self.emit("}")

    def visit_DoWhileNode(self, node):
        self.validate_record_scalar_context(node.condition, "do-while condition")
        condition = self.visit(node.condition)
        self.emit(f"{node.loop_attribute}do {{")

        self.emit_scoped_body(getattr(node, "body", None))

        self.emit(f"}} while ({condition});")

    def visit_SwitchNode(self, node):
        self.validate_record_scalar_context(node.expression, "switch expression")
        expression = self.visit(node.expression)
        self.emit(f"switch ({expression}) {{")

        self.indent_level += 1
        with self.body_scope():
            self.emit_switch_cases(node)
        self.indent_level -= 1
        self.emit("}")

    def emit_switch_cases(self, node):
        """Case labels share the enclosing switch scope until a nested block opens."""
        ordered_cases = getattr(node, "ordered_cases", None)
        if ordered_cases is not None:
            for case in ordered_cases:
                if case.value is None:
                    self.emit("default:")
                    self.indent_level += 1
                    for stmt in getattr(case, "body", []):
                        self.emit_statement(stmt)
                    self.indent_level -= 1
                else:
                    self.visit(case)
        else:
            for case in getattr(node, "cases", []):
                self.visit(case)

            if getattr(node, "default_case", None) is not None:
                self.emit("default:")
                self.indent_level += 1
                for stmt in node.default_case:
                    self.emit_statement(stmt)
                self.indent_level -= 1

    def visit_CaseNode(self, node):
        value = self.visit(node.value)
        self.emit(f"case {value}:")

        self.indent_level += 1
        for stmt in getattr(node, "body", []):
            self.emit_statement(stmt)
        self.indent_level -= 1

    def visit_TernaryOpNode(self, node):
        self.validate_record_scalar_context(node.condition, "ternary condition")
        condition = grouped_operand(self, node.condition)
        true_expr = grouped_operand(self, node.true_expr)
        false_expr = grouped_operand(self, node.false_expr)
        return f"({condition} ? {true_expr} : {false_expr})"
