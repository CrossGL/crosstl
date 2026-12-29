"""Conditions of CUDA and HIP statements that declare a variable, and the init-statements before them.

``if (int x = f(); x > 0) A else B`` means ``{ int x = f(); if (x > 0) A else B }`` (C++17 [stmt.if]/3), and
``if (int x = f())`` tests the variable it declares, which stays in scope in both branches ([stmt.stmt]/3). ``switch``
takes the same headers. The parsers read the declarations apart from the condition, and :func:`in_block` puts the
statement into a block that starts with them, so that the names end with the statement.

``while (int x = f()) A`` declares a new variable in each iteration ([stmt.while]/2): it means
``while (true) { int x = f(); if (!x) break; A }``, and a ``for`` condition does the same. The variable is in scope in
the step of a ``for`` too ([stmt.for]/1). A step that names it moves to the end of the body, and a body with a
``continue``, which goes on with the step, runs in a loop of its own:

.. code-block:: c++

    for (; int x = f(i); i += x) A         for (; true;) { int x = f(i); if (!x) break; do A while (false); i += x; }

A ``break`` in ``A`` then only leaves the inner loop, so a flag tells the outer one to end.
"""

from __future__ import annotations

from ..common_ast import (
    AssignmentNode,
    ASTNode,
    BlockNode,
    BreakNode,
    ContinueNode,
    DoWhileNode,
    ForNode,
    IfNode,
    RangeForNode,
    SwitchNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)

__all__ = [
    "for_with_test",
    "has_outside_brackets",
    "in_block",
    "loop_test",
    "loop_with_test",
]

_OPENING = frozenset({"LPAREN", "LBRACKET", "LBRACE"})
_CLOSING = frozenset({"RPAREN", "RBRACKET", "RBRACE"})
_LOOPS = (ForNode, RangeForNode, WhileNode, DoWhileNode)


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


def _names(node, name):
    """Whether ``node`` has ``name`` in one of its fields, as a string or as the name of a node."""
    if isinstance(node, (list, tuple)):
        return any(_names(item, name) for item in node)
    if isinstance(node, ASTNode):
        return any(_names(value, name) for value in vars(node).values())
    return node == name


def _jumps(node, kind, owners):
    """Whether ``node`` has a jump of ``kind`` that belongs to the statement around it, not to one of ``owners``."""
    if isinstance(node, (list, tuple)):
        return any(_jumps(item, kind, owners) for item in node)
    if isinstance(node, kind):
        return True
    if not isinstance(node, ASTNode) or isinstance(node, owners):
        return False
    return any(_jumps(value, kind, owners) for value in vars(node).values())


def _flag_breaks(node, flag):
    """``node`` with ``flag`` set before each ``break`` that belongs to the loop around it."""
    if isinstance(node, list):
        return [_flag_breaks(item, flag) for item in node]
    if isinstance(node, BreakNode):
        return BlockNode([AssignmentNode(flag, "true"), node])
    if isinstance(node, ASTNode) and not isinstance(node, (*_LOOPS, SwitchNode)):
        for field, value in vars(node).items():
            if isinstance(value, (list, ASTNode)):
                setattr(node, field, _flag_breaks(value, flag))
    return node


def for_with_test(init, declarations, condition, update, body, used_names):
    """The ``for`` loop whose condition is ``condition`` after ``declarations``. ``used_names`` are the program's."""
    leading, test = loop_test(declarations, condition)
    if update is None or not any(_names(update, item.name) for item in declarations):
        return ForNode(init, test, update, loop_with_test(leading, body))
    statements = loop_with_test(leading, body)
    if _jumps(body, ContinueNode, _LOOPS):
        inner = body if isinstance(body, list) else [body]
        ended = []
        if _jumps(body, BreakNode, (*_LOOPS, SwitchNode)):
            flag = "loop_ended"
            while flag in used_names:
                flag += "_"
            leading = [*leading, VariableNode("bool", flag, "false")]
            inner = _flag_breaks(inner, flag)
            ended = [IfNode(flag, [BreakNode()], None)]
        statements = [*leading, DoWhileNode(inner, "false"), *ended]
    steps = update if isinstance(update, list) else [update]
    return ForNode(init, test, None, [*statements, *steps])
