"""Names for the pointers that arrays of pointers are made from.

:mod:`.memory_pointer_arrays` writes an array of pointers as offsets from one pointer that keeps its value. MLX's row
reductions move that pointer first, and pass one pointer where a function takes an array of them:

.. code-block:: c

    in += lane * 4;                                 const device T* in_moved = in + lane * 4;
    rows[0] = in;                                   rows[0] = in_moved;

    reduce(&total, &row);                           const device T* row_item[1]; row_item[0] = row;
                                                    float total_item[1]; total_item[0] = total;
                                                    reduce(total_item, row_item);
                                                    total = total_item[0];
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes
from .hub_types import call_name
from .memory_places import literal_int
from .rewrite import child_slots, clone, get_child

__all__ = ["name_pointer_array_sources"]


def _is_array(declared):
    return isinstance(declared, A.ArrayType) and isinstance(
        declared.element_type, A.PointerType
    )


def name_pointer_array_sources(functions) -> None:
    """Give the pointers that become elements of an array a name of their own in the bodies of ``functions``."""
    singles, values = {}, {}
    for function in functions:
        for position, parameter in enumerate(function.parameters or []):
            declared = parameter.param_type
            if isinstance(declared, A.ArrayType):
                found = singles if _is_array(declared) else values
                key = function.name, len(function.parameters), position
                found[key] = found is singles and declared.size is None
                found[key] |= literal_int(declared.size) == 1
    for function in functions:
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        nodes = list(function_body_nodes(function))
        if any(singles.values()):
            _pass_items(function, nodes, singles)
        if any(values.values()):
            _pass_values(function, nodes, values)
        if any(_is_array(getattr(node, "var_type", None)) for node in nodes):
            _name_moved_parameters(function)


def _unique(base, function):
    names = {parameter.name for parameter in function.parameters or []}
    names |= {getattr(node, "name", None) for node in function_body_nodes(function)}
    name, count = base, 1
    while name in names:
        count += 1
        name = f"{base}_{count}"
    return name


def _mentions(node, name):
    if isinstance(node, A.IdentifierNode) and node.name == name:
        return 1
    children = (get_child(node, field, key) for field, key in child_slots(node))
    return sum(_mentions(child, name) for child in children if child is not None)


def _blocks(function):
    for node in [function.body, *function_body_nodes(function)]:
        if isinstance(node, A.BlockNode) and isinstance(node.statements, list):
            yield node


def _single(node, singles):
    """The positions of the arguments ``&p`` of the call ``node`` for parameters that are arrays of one pointer."""
    if not isinstance(node, A.FunctionCallNode):
        return
    for index, argument in enumerate(node.arguments):
        if (
            singles.get((call_name(node), len(node.arguments), index))
            and isinstance(argument, A.UnaryOpNode)
            and argument.operator == "&"
            and isinstance(argument.operand, A.IdentifierNode)
        ):
            yield index


def _pass_items(function, nodes, singles):
    """Pass an array of one pointer for ``&p``, where nothing reads ``p`` after the call."""
    pointers = {
        node.name: node
        for node in nodes
        if isinstance(node, A.VariableNode) and isinstance(node.var_type, A.PointerType)
    }
    for block in _blocks(function):
        for statement in list(block.statements):
            call = getattr(statement, "expression", None)
            for index in _single(call, singles):
                name = call.arguments[index].operand.name
                if name not in pointers or _mentions(statement, name) != 1:
                    continue
                item = _unique(f"{name}_item", function)
                if _fill(function, block, statement, pointers[name], item):
                    call.arguments[index] = A.IdentifierNode(item)
                    nodes[:] = function_body_nodes(function)


def _pass_values(function, nodes, values):
    """Pass an array of one element for ``&x`` of a local ``x`` that is no array."""
    held = {
        node.name: node
        for node in nodes
        if isinstance(node, A.VariableNode)
        and not isinstance(node.var_type, (A.ArrayType, A.PointerType))
        and node.var_type is not None
    }
    for block in _blocks(function):
        result = []
        for statement in block.statements:
            call, after = getattr(statement, "expression", None), []
            for index in _single(call, values):
                name = call.arguments[index].operand.name
                if name not in held or _mentions(statement, name) != 1:
                    continue
                item = _unique(f"{name}_item", function)
                declared = _item(item, held[name], A.IdentifierNode(name))
                result += declared
                element = clone(declared[1].expression.target)
                written = A.AssignmentNode(A.IdentifierNode(name), element)
                after.append(A.ExpressionStatementNode(written))
                call.arguments[index] = A.IdentifierNode(item)
            result += [statement, *after]
        block.statements[:] = result


def _fill(function, block, statement, pointer, item):
    """Declare the array ``item`` of the one pointer ``pointer`` before ``statement``, if no other statement reads it."""
    name, statements = pointer.name, block.statements
    position = next(k for k, other in enumerate(statements) if other is statement)
    if pointer in statements[:position]:
        others = (other for other in statements if other not in (pointer, statement))
        if any(_mentions(other, name) for other in others):
            return False
        statements[position:position] = _item(item, pointer, A.IdentifierNode(name))
        return True
    # ``p`` is declared outside and set again before each call.
    sets = [
        node
        for node in function_body_nodes(function)
        if isinstance(node, A.AssignmentNode) and _changes(node, name)
    ]
    found = [
        k
        for k, other in enumerate(statements[:position])
        if getattr(other, "expression", other) in sets
    ]
    if (
        not found
        or pointer.initial_value is not None
        or any(node.operator != "=" for node in sets)
        or _mentions(function.body, name) != len(sets) + 1
    ):
        return False
    stored = getattr(statements[found[-1]], "expression", statements[found[-1]])
    statements[found[-1] : found[-1] + 1] = _item(item, pointer, stored.value)
    return True


def _item(name, pointer, value):
    """``T* name[1]; name[0] = value;``"""
    size = A.LiteralNode(1, A.PrimitiveType("int"))
    declared = A.ArrayType(copy.deepcopy(pointer.var_type), size)
    first = A.LiteralNode(0, A.PrimitiveType("int"))
    element = A.ArrayAccessNode(A.IdentifierNode(name), first)
    stored = A.AssignmentNode(element, value)
    qualifiers = [q for q in pointer.qualifiers or [] if str(q) != "const"]
    if isinstance(pointer.var_type, A.PointerType):
        qualifiers = list(pointer.qualifiers or [])
    return [
        A.VariableNode(name, declared, None, qualifiers=qualifiers),
        A.ExpressionStatementNode(stored),
    ]


def _moved(statement, names):
    """The parameter of ``names`` that ``statement`` adds an offset to, or ``None``."""
    node = getattr(statement, "expression", statement)
    if (
        isinstance(node, A.AssignmentNode)
        and node.operator in ("+=", "-=")
        and isinstance(node.target, A.IdentifierNode)
        and node.target.name in names
    ):
        return node
    return None


def _declared(pointer):
    return getattr(pointer, "var_type", None) or pointer.param_type


def _changes(node, name):
    target = None
    if isinstance(node, A.AssignmentNode):
        target = node.target
    elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
        target = node.operand
    return isinstance(target, A.IdentifierNode) and target.name == name


def _name_moved_parameters(function):
    """Declare a pointer for a parameter or a local that one statement of the body moves, once and for all."""
    pointers = {
        parameter.name: parameter
        for parameter in function.parameters or []
        if isinstance(parameter.param_type, A.PointerType)
        and not {"inout", "out"} & {str(q).lower() for q in parameter.qualifiers or []}
    }
    statements = function.body.statements
    for position, statement in enumerate(statements):
        if isinstance(statement, A.VariableNode):
            if statement.initial_value is not None and isinstance(
                statement.var_type, A.PointerType
            ):
                pointers[statement.name] = statement
            continue
        moved = _moved(statement, pointers)
        if moved is None:
            continue
        name = moved.target.name
        nodes = list(function_body_nodes(function))
        source = pointers[name]
        shadowed = any(
            isinstance(node, (A.VariableNode, A.ParameterNode))
            and node.name == name
            and node is not source
            for node in nodes
        )
        if shadowed or sum(_changes(node, name) for node in nodes) != 1:
            continue
        local = _unique(f"{name}_moved", function)
        for later in statements[position + 1 :]:
            for node in [later, *later.walk()]:
                if isinstance(node, A.IdentifierNode) and node.name == name:
                    node.name = node.identifier = local
        value = A.BinaryOpNode(A.IdentifierNode(name), moved.operator[0], moved.value)
        statements[position] = A.VariableNode(
            local,
            copy.deepcopy(_declared(source)),
            value,
            qualifiers=[q for q in source.qualifiers or [] if str(q).lower() != "in"],
        )
