"""Which GLSL expressions can change what another expression reads, or must not be evaluated twice."""

from .OpenglAst import (
    AssignmentNode,
    ASTNode,
    FunctionCallNode,
    PostfixOpNode,
    UnaryOpNode,
    VariableNode,
)

# Atomics, sparse lookups that return the texel in an ``out`` parameter, and steps of a ray query.
_WRITING_PREFIXES = ("atomic", "imageAtomic", "sparse", "rayQuery")
# The other built-in functions with ``out`` parameters (GLSL 4.60 sections 8.3 and 8.8).
_WITH_OUT_PARAMETERS = frozenset(
    "modf frexp uaddCarry usubBorrow umulExtended imulExtended".split()
)


def has_side_effects(expression, user_functions):
    """Whether ``expression`` contains an assignment, a step or a call that can write something.

    A function of the program may write a global or an argument, so each call of one of the ``user_functions`` counts,
    as does a built-in function that writes memory or an ``out`` parameter.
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
                name in user_functions
                or name in _WITH_OUT_PARAMETERS
                or name.startswith(_WRITING_PREFIXES)
            ):
                return True
        stack.extend(vars(node).values())
    return False
