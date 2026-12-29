"""Which GLSL expressions can change what another expression reads, or must not be evaluated twice."""

from .OpenglAst import (
    AssignmentNode,
    ASTNode,
    FunctionCallNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)

_ATOMICS = ("atomic", "imageAtomic")


def has_side_effects(expression, user_functions):
    """Whether ``expression`` contains an assignment, a step, an atomic or a call of one of the ``user_functions``.

    A function of the program may write a global or an argument, so each call of one counts.
    """
    stack = [expression]
    while stack:
        node = stack.pop()
        if isinstance(node, (list, tuple)):
            stack.extend(node)
            continue
        if not isinstance(node, ASTNode):
            continue
        if isinstance(node, AssignmentNode):
            return True
        if isinstance(node, (UnaryOpNode, PostfixOpNode)) and node.op in ("++", "--"):
            return True
        if isinstance(node, FunctionCallNode):
            name = node.name.name if isinstance(node.name, VariableNode) else node.name
            if isinstance(name, str) and (
                name in user_functions or name.startswith(_ATOMICS)
            ):
                return True
        stack.extend(vars(node).values())
    return False
