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
    """Yield names from one statement, including words in expressions kept as text.

    A lowered expression can have several paths to the same operand. Visit
    each node once here. Each nested statement starts a fresh walk because
    the same operand can occur under a different declaration there.
    """
    pending = [node]
    seen = set()
    while pending:
        value = pending.pop()
        if value is None:
            continue
        if isinstance(value, str):
            yield from _WORD.findall(value)
            continue
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, IdentifierNode):
            yield value.name
        elif isinstance(value, VariableNode):
            initial = getattr(value, "initial_value", None)
            if initial is not None:
                pending.append(initial)
            elif (
                getattr(value, "var_type", None) is None
                and getattr(value, "vtype", None) is None
            ):
                yield value.name
        elif isinstance(value, ArrayNode):
            continue
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple, set)):
            pending.extend(value)
        elif hasattr(value, "__dict__"):
            for key, child in vars(value).items():
                if key in {"name", "type_name", "var_type", "vtype", "parent"}:
                    continue
                if key in {"body", "if_body", "else_body", "statements"}:
                    if hasattr(child, "statements"):
                        yield from _block_uses(child.statements)
                        continue
                    if isinstance(child, list):
                        yield from _block_uses(child)
                        continue
                pending.append(child)
