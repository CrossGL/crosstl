"""Operator expressions in the CrossGL parser: ranges, assignments, the binary precedence levels, unary operators and C-style casts."""

import sys

from ..ast import (
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    PointerReinterpretNode,
    PointerType,
    RangeNode,
    TernaryOpNode,
    UnaryOpNode,
)
from ..refusals import CrossGLSyntaxError
from .vocabulary import RESOURCE_ADDRESS_SPACE_NAMES

# Binary operator tokens and their precedence levels, lowest first, as in C (C17 section 6.5). ``^^``, which C does not
# have, binds between ``||`` and ``&&``, as in GLSL (GLSL 4.60 section 5.1).
BINARY_LEVELS = {
    "LOGICAL_OR": 0,
    "LOGICAL_XOR": 1,
    "LOGICAL_AND": 2,
    "BITWISE_OR": 3,
    "BITWISE_XOR": 4,
    "BITWISE_AND": 5,
    "EQUAL": 6,
    "NOT_EQUAL": 6,
    "LESS_THAN": 7,
    "GREATER_THAN": 7,
    "LESS_EQUAL": 7,
    "GREATER_EQUAL": 7,
    "BITWISE_SHIFT_LEFT": 8,
    "BITWISE_SHIFT_RIGHT": 8,
    "PLUS": 9,
    "MINUS": 9,
    "MULTIPLY": 10,
    "DIVIDE": 10,
    "MOD": 10,
}
# Operators that join comparisons: ``a < b && c > (d)`` and ``a < b == c > (d)`` hold no generic argument list. An
# argument with one of them is written in parentheses, ``f<(N & 3)>(x)``.
_JOINING_OPERATORS = {
    "LOGICAL_OR": "||",
    "LOGICAL_XOR": "^^",
    "LOGICAL_AND": "&&",
    "EQUAL": "==",
    "NOT_EQUAL": "!=",
    "BITWISE_AND": "&",
    "BITWISE_OR": "|",
    "BITWISE_XOR": "^",
}
# Operators whose result is a boolean.
_BOOLEAN_OPERATORS = frozenset({"&&", "||", "==", "!=", "<", ">", "<=", ">="})

# The deepest nesting of expressions (parentheses, call arguments, subscripts, prefix operators, chained
# assignments) the parser accepts: Clang's default bracket depth (-fbracket-depth=256), four times the 63 levels of
# parenthesized expressions C17 section 5.2.4.1 requires. Deeper input is refused with a CrossGLSyntaxError instead
# of exhausting the Python stack.
MAX_EXPRESSION_NESTING = 256
# Python frames one nesting level may take (about nine through a parenthesized operand), with margin. The parser
# raises the recursion limit by this much per level while it reads an expression, and restores it afterwards.
_FRAMES_PER_NESTING_LEVEL = 12
_GENERIC_CLOSERS = frozenset({"GREATER_THAN", "BITWISE_SHIFT_RIGHT"})


class ParserOperatorExpressionMixin:
    """Operator expression members of ``Parser``."""

    # How many expressions enclose the one being read; see MAX_EXPRESSION_NESTING.
    expression_nesting = 0

    def enter_nested_expression(self):
        """Count one more enclosing expression, refusing input nested deeper than ``MAX_EXPRESSION_NESTING``.

        Returns the depth to restore with :meth:`leave_nested_expression`.
        """
        depth = self.expression_nesting
        if depth >= MAX_EXPRESSION_NESTING:
            raise CrossGLSyntaxError(
                f"expression nested more than {MAX_EXPRESSION_NESTING} levels deep"
            )
        self.expression_nesting = depth + 1
        return depth

    def parse_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse an expression using the highest-precedence entry point."""
        return self.parse_assignment_expression(
            stop_at_generic_close, reject_logical_at_top_level
        )

    def parse_range_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse range and inclusive-range expressions."""
        left = self.parse_ternary_expression(
            stop_at_generic_close, reject_logical_at_top_level
        )

        if self.current_token[0] in ["RANGE", "RANGE_INCLUSIVE"]:
            inclusive = self.current_token[0] == "RANGE_INCLUSIVE"
            self.eat(self.current_token[0])
            right = self.parse_ternary_expression(
                stop_at_generic_close, reject_logical_at_top_level
            )
            return RangeNode(left, right, inclusive=inclusive)

        return left

    def parse_assignment_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse assignment and compound-assignment expressions.

        Every nested expression is read through here, so this counts the nesting depth; the outermost expression
        raises the recursion limit enough for ``MAX_EXPRESSION_NESTING`` levels while it is read.
        """
        depth = self.enter_nested_expression()
        limit = None
        if depth == 0:
            limit = sys.getrecursionlimit()
            sys.setrecursionlimit(
                limit + MAX_EXPRESSION_NESTING * _FRAMES_PER_NESTING_LEVEL
            )
        try:
            return self.parse_assignment_operators(
                stop_at_generic_close, reject_logical_at_top_level
            )
        finally:
            self.expression_nesting = depth
            if limit is not None:
                sys.setrecursionlimit(limit)

    def parse_assignment_operators(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse an assignment or compound assignment, or the expression without one."""
        left = self.parse_range_expression(
            stop_at_generic_close, reject_logical_at_top_level
        )

        if self.current_token[0] in [
            "EQUALS",
            "ASSIGN_ADD",
            "ASSIGN_SUB",
            "ASSIGN_MUL",
            "ASSIGN_DIV",
            "ASSIGN_MOD",
            "ASSIGN_XOR",
            "ASSIGN_OR",
            "ASSIGN_AND",
            "ASSIGN_SHIFT_LEFT",
            "ASSIGN_SHIFT_RIGHT",
        ]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            right = self.parse_assignment_expression(
                stop_at_generic_close, reject_logical_at_top_level
            )
            if op == "=":
                self.constrain_cooperative_matrix_result(
                    right,
                    self.cooperative_matrix_expression_type(left),
                    "assignment target",
                )
            return AssignmentNode(left, right, op)

        return left

    def parse_ternary_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse a ternary conditional expression."""
        condition = self.parse_binary_expression(
            0, stop_at_generic_close, reject_logical_at_top_level
        )

        if self.current_token[0] == "QUESTION":
            self.eat("QUESTION")
            true_expr = self.parse_expression(
                stop_at_generic_close, reject_logical_at_top_level
            )
            self.eat("COLON")
            false_expr = self.parse_ternary_expression(
                stop_at_generic_close, reject_logical_at_top_level
            )
            return TernaryOpNode(condition, true_expr, false_expr)

        return condition

    def parse_logical_or_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse logical OR expressions."""
        return self.parse_binary_expression(
            0, stop_at_generic_close, reject_logical_at_top_level
        )

    def parse_logical_and_expression(
        self, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse logical AND expressions."""
        return self.parse_binary_expression(
            2, stop_at_generic_close, reject_logical_at_top_level
        )

    def parse_bitwise_or_expression(self, stop_at_generic_close=False):
        """Parse bitwise OR expressions."""
        return self.parse_binary_expression(3, stop_at_generic_close)

    def parse_bitwise_xor_expression(self, stop_at_generic_close=False):
        """Parse bitwise XOR expressions."""
        return self.parse_binary_expression(4, stop_at_generic_close)

    def parse_bitwise_and_expression(self, stop_at_generic_close=False):
        """Parse bitwise AND expressions."""
        return self.parse_binary_expression(5, stop_at_generic_close)

    def parse_equality_expression(self, stop_at_generic_close=False):
        """Parse equality and inequality expressions."""
        return self.parse_binary_expression(6, stop_at_generic_close)

    def parse_relational_expression(self, stop_at_generic_close=False):
        """Parse relational comparison expressions."""
        return self.parse_binary_expression(7, stop_at_generic_close)

    def parse_shift_expression(self, stop_at_generic_close=False):
        """Parse bit-shift expressions."""
        return self.parse_binary_expression(8, stop_at_generic_close)

    def parse_additive_expression(self, stop_at_generic_close=False):
        """Parse addition and subtraction expressions."""
        return self.parse_binary_expression(9, stop_at_generic_close)

    def parse_multiplicative_expression(self, stop_at_generic_close=False):
        """Parse multiplication, division, and modulo expressions."""
        return self.parse_binary_expression(10, stop_at_generic_close)

    def parse_binary_expression(
        self, level, stop_at_generic_close=False, reject_logical_at_top_level=False
    ):
        """Parse the binary operators of precedence ``level`` (:data:`BINARY_LEVELS`) and above.

        Precedence climbing: one loop takes the operators of every level, each left-associative, so an operand costs
        a constant number of calls rather than one per precedence level, and a parenthesised operand nests a few
        frames deep instead of a dozen.
        """
        left = self.parse_power_expression(stop_at_generic_close)
        return self.climb_binary_operators(
            left, level, stop_at_generic_close, reject_logical_at_top_level
        )

    def binary_operator_level(self, stop_at_generic_close):
        """The precedence level of the current token as a binary operator, or ``None``.

        In a generic argument list, ``>`` and ``>>`` close the list instead.
        """
        kind = self.current_token[0]
        if stop_at_generic_close and kind in _GENERIC_CLOSERS:
            return None
        return BINARY_LEVELS.get(kind)

    def climb_binary_operators(
        self, left, level, stop_at_generic_close, reject_logical_at_top_level
    ):
        """Extend ``left`` with the binary operators of precedence ``level`` and above that follow it."""
        while True:
            found = self.binary_operator_level(stop_at_generic_close)
            if found is None or found < level:
                return left
            kind, op = self.current_token[0], self.current_token[1]
            if reject_logical_at_top_level and kind in _JOINING_OPERATORS:
                raise CrossGLSyntaxError(
                    f"Top-level '{_JOINING_OPERATORS[kind]}' is not allowed in a generic argument list in "
                    "expression context"
                )
            self.eat(kind)
            right = self.parse_power_expression(stop_at_generic_close)
            following = self.binary_operator_level(stop_at_generic_close)
            if following is not None and following > found:
                right = self.climb_binary_operators(
                    right, found + 1, stop_at_generic_close, reject_logical_at_top_level
                )
            if kind == "LOGICAL_XOR":
                # Two booleans that differ. No target but GLSL has the operator.
                left = BinaryOpNode(
                    self.truth_value(left), "!=", self.truth_value(right)
                )
            else:
                left = BinaryOpNode(left, op, right)

    @staticmethod
    def truth_value(node):
        """``node`` as a boolean: ``bool(node)`` unless the expression is one by its form."""
        if (
            (isinstance(node, BinaryOpNode) and node.op in _BOOLEAN_OPERATORS)
            or (isinstance(node, UnaryOpNode) and node.op == "!")
            or (isinstance(node, LiteralNode) and isinstance(node.value, bool))
        ):
            return node
        return FunctionCallNode(IdentifierNode("bool"), [node])

    def parse_power_expression(self, stop_at_generic_close=False):
        """Parse exponentiation syntax into the canonical ``pow`` intrinsic."""
        left = self.parse_unary_expression(stop_at_generic_close)

        if self.current_token[0] == "POWER":
            self.eat("POWER")
            right = self.parse_power_expression(stop_at_generic_close)
            return FunctionCallNode(IdentifierNode("pow"), [left, right])

        return left

    def parse_unary_expression(self, stop_at_generic_close=False):
        """Parse prefix unary expressions."""
        cast_expression = self.try_parse_c_style_cast(stop_at_generic_close)
        if cast_expression is not None:
            return cast_expression

        if self.current_token[0] in [
            "NOT",
            "MINUS",
            "PLUS",
            "MULTIPLY",
            "BITWISE_NOT",
            "BITWISE_AND",
            "INCREMENT",
            "DECREMENT",
        ]:
            op = self.current_token[1]
            self.eat(self.current_token[0])
            depth = self.enter_nested_expression()
            try:
                operand = self.parse_unary_expression(stop_at_generic_close)
            finally:
                self.expression_nesting = depth
            return UnaryOpNode(op, operand)

        return self.parse_postfix_expression()

    def current_token_is_keyword_spelled_operand(self):
        """Whether the current keyword token is a name used as a cast operand.

        Source languages without CrossGL's keywords use names such as ``from``,
        which the expression parser reads as identifiers: ``(uint8)from``.
        """
        token_type = self.current_token[0]
        return (
            token_type != "IDENTIFIER"
            and token_type not in self.EXPRESSION_CONTINUATION_KEYWORDS
            and self.current_token_is_binding_identifier()
        )

    def try_parse_c_style_cast(self, stop_at_generic_close=False):
        """Parse a C-style cast ``(type)operand`` into a constructor call.

        The Metal/HLSL/GLSL reverse code generators emit C-style casts such as
        ``(int64)tid``. These are lowered to the equivalent function-style
        constructor call ``int64(tid)`` (a ``FunctionCallNode`` with the type
        name as callee) so the existing scalar/vector cast handling applies.

        Pointer targets and type keywords are unambiguous casts. Identifier-led
        scalar targets remain speculative so ordinary parenthesized expressions
        like ``(a) * b`` are never misparsed.
        """
        if self.current_token[0] != "LPAREN":
            return None
        if not (
            self.next_token_starts_type()
            or self.token_is_c_style_cast_address_space(self.peek())
            or self.peek()[0] == "CONST"
        ):
            return None

        saved_pos = self.pos
        saved_token = self.current_token
        token_mark = self.mark_token_edits()

        def restore():
            self.undo_token_edits(token_mark)
            self.pos = saved_pos
            self.current_token = saved_token

        try:
            self.eat("LPAREN")
            address_spaces = []
            is_const = False
            while self.current_token[0] == "CONST" or (
                self.token_is_c_style_cast_address_space(self.current_token)
            ):
                if self.current_token[0] == "CONST":
                    if is_const:
                        raise CrossGLSyntaxError(
                            "Duplicate const qualifier in C-style cast target"
                        )
                    is_const = True
                else:
                    address_spaces.append(str(self.current_token[1]).lower())
                self.eat(self.current_token[0])

            if not self.is_type_token():
                restore()
                return None
            # Type names such as ``int64``/``uint64`` and user structs are lexed
            # as identifiers, which are ambiguous with variables. Permit a
            # complete generic type-id to enter the speculative type parser;
            # malformed generic syntax and comparisons restore the token stream.
            identifier_type = self.current_token[0] == "IDENTIFIER"
            if identifier_type and self.peek()[0] not in {
                "RPAREN",
                "MULTIPLY",
                "LESS_THAN",
            }:
                restore()
                return None
            target_type = self.parse_type()
            if self.current_token[0] != "RPAREN":
                restore()
                return None
            self.eat("RPAREN")
        except Exception:
            restore()
            return None

        unambiguous_target = (
            not identifier_type
            or isinstance(target_type, PointerType)
            or bool(address_spaces)
            or is_const
        )

        if address_spaces or is_const:
            if not isinstance(target_type, PointerType):
                raise CrossGLSyntaxError(
                    "Qualified C-style cast target must be a pointer type"
                )
            unique_address_spaces = set(address_spaces)
            if len(unique_address_spaces) > 1:
                raise CrossGLSyntaxError(
                    "Conflicting address spaces in C-style cast target: "
                    + ", ".join(address_spaces)
                )
            if address_spaces:
                target_type.address_space = address_spaces[0]
            if is_const:
                target_type.is_mutable = False

        # Pointer targets and keyword types accept prefix operators in the
        # operand. Identifier scalar casts still require a primary start so
        # ``(a) * b`` remains multiplication.
        allowed_operand_starts = (
            self.CAST_OPERAND_START_TOKENS
            if unambiguous_target
            else self.UNAMBIGUOUS_CAST_OPERAND_START_TOKENS
        )
        if (
            self.current_token[0] not in allowed_operand_starts
            and not self.is_type_token()
            and not self.current_token_is_keyword_spelled_operand()
        ):
            if not unambiguous_target:
                restore()
                return None

            token_type, token_value = self.current_token
            raise CrossGLSyntaxError(
                "Expected expression after C-style cast, "
                f"got {token_type} {token_value!r}"
            )

        try:
            operand = self.parse_unary_expression(stop_at_generic_close)
        except Exception:
            if unambiguous_target:
                raise
            restore()
            return None

        if isinstance(target_type, PointerType):
            return PointerReinterpretNode(operand, target_type)

        type_name = self.format_type_argument(target_type)
        return FunctionCallNode(IdentifierNode(type_name), [operand])

    def next_token_starts_type(self):
        """Whether the token following the current one can begin a type.

        This is a cheap gate for cast detection; ``try_parse_c_style_cast``
        performs the precise disambiguation (identifier types must be closed by
        ``)`` and followed by an unambiguous operand).
        """
        next_token = self.peek()
        saved_token = self.current_token
        self.current_token = next_token
        try:
            return self.is_type_token()
        finally:
            self.current_token = saved_token

    @staticmethod
    def token_is_c_style_cast_address_space(token):
        """Return whether ``token`` is a resource address-space qualifier."""
        return str(token[1]).lower() in RESOURCE_ADDRESS_SPACE_NAMES

    def current_token_is_tuple_field_number(self):
        """Return whether the current token is ``.N``, a float token that follows an operand as a tuple field."""
        token_type, token_value = self.current_token
        if token_type != "FLOAT_NUMBER":
            return False
        digits = str(token_value)[1:]
        return (
            str(token_value).startswith(".") and digits.isascii() and digits.isdigit()
        )
