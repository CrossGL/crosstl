"""Headers of ``if`` and ``switch`` statements that declare a variable or start with an init-statement.

``if (T x = f(); x > 0) A else B`` means ``{ T x = f(); if (x > 0) A else B }`` ([stmt.if]/3), and
``if (T x = f())`` tests the variable it declares, which stays in scope in both branches ([stmt.stmt]/3). ``switch``
takes the same headers ([stmt.switch]/7). The parser returns the declarations apart from the condition, and the
statement goes into a block that starts with them.

``while (T x = f()) A`` declares a new variable in each iteration ([stmt.while]/2): it means
``while (true) { T x = f(); if (!x) break; A }``, and a ``for`` condition does the same.
"""

from __future__ import annotations

from ..MetalAst import (
    AssignmentNode,
    BlockNode,
    BreakNode,
    IfNode,
    UnaryOpNode,
    VariableNode,
)

_OPENING = frozenset({"LPAREN", "LBRACKET", "LBRACE"})
_CLOSING = frozenset({"RPAREN", "RBRACKET", "RBRACE"})
_MEMBER_ACCESS = frozenset({"DOT", "ARROW", "SCOPE"})


class MetalSelectionHeaderMixin:
    """Selection statement header members of ``MetalParser``."""

    def parse_selection_header(self):
        """Parse ``(init-statement? condition)`` and return ``(leading statements, condition)``."""
        self.eat("LPAREN")
        leading = []
        if self.selection_header_token("SEMICOLON") is not None:
            leading = self.parse_init_statement()
        declarations, condition = self.parse_condition()
        self.eat("RPAREN")
        return leading + declarations, condition

    def parse_condition(self):
        """``(declarations, condition)`` of ``T x = f()`` or of an expression."""
        leading = []
        if self.is_condition_declaration():
            declaration = self.parse_init_declarator(*self.parse_type_specifier())
            leading.append(declaration)
            variable = (
                declaration.left
                if isinstance(declaration, AssignmentNode)
                else declaration
            )
            condition = VariableNode("", variable.name)
        else:
            condition = self.parse_expression(allow_comma=True)
        return leading, condition

    def parse_loop_condition(self):
        """``(statements, condition)``: the statements end an iteration of an endless loop when a declared condition fails."""
        leading, condition = self.parse_condition()
        if not leading:
            return [], condition
        ended = IfNode(if_chain=[(UnaryOpNode("!", condition), [BreakNode()])])
        return [*leading, ended], "true"

    @staticmethod
    def with_loop_condition(leading, body):
        """The ``body`` of a loop after the statements of its condition."""
        return [*leading, BlockNode(body)] if leading else body

    def selection_header_token(self, token_type):
        """The index of the header's first ``token_type`` outside nested brackets, or ``None``."""
        depth = 0
        for index in range(self.pos, len(self.tokens)):
            current = self.tokens[index][0]
            if depth == 0 and current == token_type:
                return index
            if current in _OPENING:
                depth += 1
            elif current in _CLOSING:
                if depth == 0:
                    return None
                depth -= 1
        return None

    def else_if_declares_a_variable(self):
        """Whether the ``else if`` at the current token has a header that declares or starts with a statement."""
        position = self.pos
        while self.tokens[self.pos][0] not in ("LPAREN", "EOF"):
            self.pos += 1
        self.pos += 1
        self.current_token = self.tokens[self.pos]
        try:
            return (
                self.selection_header_token("SEMICOLON") is not None
                or self.is_condition_declaration()
            )
        finally:
            self.pos = position
            self.current_token = self.tokens[position]

    def is_condition_declaration(self):
        """Whether the condition is ``T x = ...`` or ``T x{...}``: a name after a type, not the assignment ``x = ...``."""
        name_end = self.selection_header_token("EQUALS")
        operators = _MEMBER_ACCESS
        if name_end is None:
            name_end = self.selection_header_token("LBRACE")
            # ``flags & Mask{1}.bits`` is an expression.
            operators = _MEMBER_ACCESS | {"MULTIPLY", "BITWISE_AND"}
        return (
            name_end is not None
            and name_end - self.pos >= 2
            and self.tokens[name_end - 2][0] not in operators
            and self.is_declaration_start()
        )

    @staticmethod
    def with_leading_statements(leading, statement):
        """``statement`` in the block that its header's declarations open."""
        return BlockNode([*leading, statement]) if leading else statement
