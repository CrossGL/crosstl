"""Conditions of CUDA and HIP statements that declare a variable, and the init-statements before them.

``if (int x = f(); x > 0) A else B`` means ``{ int x = f(); if (x > 0) A else B }`` (C++17 [stmt.if]/3), and
``if (int x = f())`` tests the variable it declares, which stays in scope in both branches ([stmt.stmt]/3). ``switch``
takes the same headers. The parsers read the declarations apart from the condition, and :func:`in_block` puts the
statement into a block that starts with them, so that the names end with the statement.

``while (int x = f()) A`` declares a new variable in each iteration ([stmt.while]/2): it means
``while (true) { int x = f(); if (!x) break; A }``, and a ``for`` condition does the same.
"""

from __future__ import annotations

from ..common_ast import BlockNode, BreakNode, IfNode, UnaryOpNode

__all__ = ["has_outside_brackets", "in_block", "loop_test", "loop_with_test"]

_OPENING = frozenset({"LPAREN", "LBRACKET", "LBRACE"})
_CLOSING = frozenset({"RPAREN", "RBRACKET", "RBRACE"})


def has_outside_brackets(token_types, wanted) -> bool:
    """Whether a type of ``wanted`` comes, outside nested brackets, before the bracket that ends ``token_types``."""
    depth = 0
    for token_type in token_types:
        if depth == 0 and token_type in wanted:
            return True
        if token_type in _OPENING:
            depth += 1
        elif token_type in _CLOSING:
            if depth == 0:
                return False
            depth -= 1
    return False


def in_block(leading, statement):
    """``statement`` in the block that the declarations of its header open."""
    return BlockNode([*leading, statement]) if leading else statement


def loop_test(declarations, condition):
    """``(statements, condition)`` of a loop: the statements declare the variable and end the loop when it is false."""
    if not declarations:
        return [], condition
    ended = IfNode(UnaryOpNode("!", condition), [BreakNode()], None)
    return [*declarations, ended], "true"


def loop_with_test(leading, body):
    """The ``body`` of a loop after the statements of :func:`loop_test`."""
    if not leading:
        return body
    if body is None:
        return leading
    return [*leading, BlockNode(body if isinstance(body, list) else [body])]
