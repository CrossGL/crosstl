"""Mojo statements that CrossGL writes as several: tuple assignments and loops over the elements of an array.

``var a, b = x, y`` declares two variables and ``a, b = b, a`` assigns two after reading both values. A loop
``for x in values`` over an ``Array`` visits its elements in order, as a loop over their indices does; ``ref x`` or a
``mut`` element writes through to the array, so its name stands for the element itself there.
"""

from __future__ import annotations

from ..common_ast import ArrayAccessNode, AssignmentNode, VariableNode

__all__ = ["array_loop_header", "tuple_statements"]


def _kind(node) -> str:
    return type(node).__name__


def _reads(node, names) -> bool:
    """Whether the expression ``node`` names one of ``names``."""
    pending = [node]
    while pending:
        item = pending.pop()
        if isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dict__"):
            if isinstance(item, VariableNode) and item.name in names:
                return True
            pending.extend(
                value for key, value in vars(item).items() if key != "parent"
            )
    return False


def _plain_name(node):
    name = getattr(node, "name", None)
    return (
        name
        if _kind(node) == "VariableNode"
        and isinstance(name, str)
        and not getattr(node, "vtype", "")
        else None
    )


def _pairs(target, value):
    """The element pairs of a tuple statement, else ``None``."""
    if _kind(target) != "TupleNode" or _kind(value) != "TupleNode":
        return None
    if len(target.elements) != len(value.elements) or any(
        _kind(element) == "TupleNode" for element in target.elements
    ):
        return None
    return list(zip(target.elements, value.elements))


def tuple_statements(generator, statement):
    """The CrossGL statements of a declaration or assignment of several variables, or ``None`` for another one."""
    kind = _kind(statement)
    declares = kind == "VariableDeclarationNode"
    if declares:
        pairs = _pairs(statement.name, getattr(statement, "initial_value", None))
    elif kind == "AssignmentNode" and statement.operator == "=":
        pairs = _pairs(statement.left, statement.right)
    else:
        return None
    if pairs is None:
        return None
    names = {name for target, _ in pairs if (name := _plain_name(target))}
    if declares and len(names) != len(pairs):
        return None
    # Mojo evaluates every value before it stores the first one.
    keeps = not declares and any(
        _kind(value) not in {"str", "int", "float"} for _, value in pairs[1:]
    )
    if declares and any(_reads(value, names) for _, value in pairs):
        keeps = True
    lines, stored = [], []
    for target, value in pairs:
        text = generator.generate_expression(value)
        type_name = generator.declared_value_type(value)
        if keeps:
            kept = generator.temporary_name("value")
            lines.append(f"{type_name or 'var'} {kept} = {text}")
            text = kept
        stored.append((target, text, type_name))
    for target, text, type_name in stored:
        name = _plain_name(target)
        if name == "_":
            if not keeps:
                lines.append(text)
            continue
        if declares or generator.is_implicit_assignment_declaration(
            AssignmentNode(target, text)
        ):
            lines.append(
                f"{type_name or 'var'} {generator.map_identifier_name(name)} = {text}"
            )
            generator.add_scoped_value_name(name)
            generator.remember_value_type(name, type_name)
        else:
            lines.append(f"{generator.generate_expression(target)} = {text}")
    return lines


def array_loop_header(generator, node):
    """``(header, element declaration, element type)`` of ``for x in array``, or ``None`` for another loop."""
    kind = generator.expression_type(node.iterable)
    if not isinstance(node.name, str) or not isinstance(kind, str):
        return None
    if not kind.endswith("]") or not generator.repeatable(node.iterable):
        return None
    base, _, sizes = kind.partition("[")
    size, _, rest = sizes.partition("]")
    if not size.isdigit():
        return None
    index = generator.temporary_name("element")
    name = generator.map_identifier_name(node.name)
    element = generator.generate_expression(
        ArrayAccessNode(node.iterable, VariableNode("", index))
    )
    return (
        f"for (int {index} = 0; {index} < {size}; {index}++) {{\n",
        f"{base}{rest} {name} = {element};\n",
        f"{base}{rest}",
    )
