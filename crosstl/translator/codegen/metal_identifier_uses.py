"""Which Metal declarations are unused, respecting the scope of each statement block."""

import re

from ..ast import ArrayNode, IdentifierNode, VariableNode

_WORD = re.compile(r"\w+")


def _declared(statement):
    if isinstance(statement, (VariableNode, ArrayNode)):
        return getattr(statement, "name", None)
    return None


def unused_locals(statements):
    """The indices and names of declarations with no subsequent use in this block.

    Keep just the most recent declaration of each name available for a use.
    A later declaration hides the earlier one, even in its own initializer.
    """
    unused = {}
    pending = {}
    for index, statement in enumerate(statements):
        name = _declared(statement)
        if name:
            pending.pop(name, None)
        if pending:
            for word in identifier_uses(statement):
                if word in pending:
                    del unused[pending.pop(word)]
                    if not pending:
                        break
        if name:
            pending[name] = index
            unused[index] = name
    return unused


def _block_uses(statements):
    """Only uses that can refer to a declaration outside this block."""
    hidden = set()
    for statement in statements:
        name = _declared(statement)
        if name:
            hidden.add(name)
        for word in identifier_uses(statement):
            if word not in hidden:
                yield word


def identifier_uses(node):
    """Yield variable names, including words in expressions kept as text."""
    if node is None:
        return
    if isinstance(node, str):
        yield from _WORD.findall(node)
    elif isinstance(node, IdentifierNode):
        yield node.name
    elif isinstance(node, VariableNode):
        value = getattr(node, "initial_value", None)
        if value is not None:
            yield from identifier_uses(value)
        elif (
            getattr(node, "var_type", None) is None
            and getattr(node, "vtype", None) is None
        ):
            yield node.name
    elif isinstance(node, ArrayNode):
        return
    elif isinstance(node, dict):
        for value in node.values():
            yield from identifier_uses(value)
    elif isinstance(node, (list, tuple, set)):
        for value in node:
            yield from identifier_uses(value)
    elif hasattr(node, "__dict__"):
        for key, value in vars(node).items():
            if key in {"name", "type_name", "var_type", "vtype", "parent"}:
                continue
            if key in {"body", "if_body", "else_body", "statements"}:
                if hasattr(value, "statements"):
                    yield from _block_uses(value.statements)
                    continue
                if isinstance(value, list):
                    yield from _block_uses(value)
                    continue
            yield from identifier_uses(value)
