"""Slang brace lists of structures with bit-fields.

slangc stores the bit-fields of a structure in hidden words before it checks brace lists, so the list
``Packed p = {a, b}`` of ``struct Packed { uint low : 5; uint high : 27; float w; }`` gives the first *word* the value
``a``. A CrossGL list has a value for each declared member, as in C++ and HLSL. A list of zeros is the same in both and
is imported as ``{}``; any other is refused, and the source can assign the members instead.
"""

import re

from ..import_refusals import SlangImportRefused
from .SlangAst import (
    AssignmentNode,
    ASTNode,
    FunctionNode,
    InitializerListNode,
    ReturnNode,
    StructNode,
    VariableNode,
)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _children(node):
    if isinstance(node, dict):
        return list(node.values())
    if isinstance(node, (list, tuple)):
        return node
    return list(vars(node).values()) if isinstance(node, ASTNode) else ()


def _structs(root):
    pending, seen, found = [root], set(), []
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, StructNode):
            found.append(node)
        pending.extend(_children(node))
    return found


def _names(type_name):
    return set(_IDENTIFIER.findall(str(type_name)))


def _is_zero(value):
    if isinstance(value, InitializerListNode):
        return all(_is_zero(element) for element in value.elements)
    text = str(getattr(value, "value", value)).rstrip("uUlLfFhH")
    try:
        return float(text) == 0
    except ValueError:
        return text == "false"


def refuse_bit_field_initializer_lists(ast):
    """Refuse a brace list that gives a value to a structure with bit-fields; a list of zeros becomes ``{}``."""
    structs = _structs(ast)
    holding = {
        struct.name
        for struct in structs
        if any(getattr(member, "bit_width", None) for member in struct.members)
    }
    if not holding:
        return
    while True:
        outer = {
            struct.name
            for struct in structs
            if struct.name not in holding
            and any(
                _names(getattr(member, "vtype", "")) & holding
                for member in struct.members
            )
        }
        if not outer:
            break
        holding |= outer

    def check(value, type_name):
        if not isinstance(value, InitializerListNode) or not value.elements:
            return
        if type_name is not None and not _names(type_name) & holding:
            return
        if _is_zero(value):
            value.elements = []
            return
        what = f"of type '{type_name}'" if type_name else "whose type is not declared"
        raise SlangImportRefused(
            [
                f"brace list {what} in a program with bit-fields: slangc gives its values to the words that store "
                "the bit-fields, not to the members; assign the members instead"
            ]
        )

    def visit(node, returned):
        if isinstance(node, FunctionNode):
            returned = getattr(node, "return_type", None)
        checked = None
        if isinstance(node, VariableNode):
            checked = node.value
            check(checked, node.vtype)
        elif isinstance(node, AssignmentNode):
            checked = node.right
            check(checked, getattr(node.left, "vtype", None))
        elif isinstance(node, ReturnNode):
            checked = node.value
            check(checked, returned)
        elif isinstance(node, InitializerListNode):
            check(node, None)
            return
        for child in _children(node):
            if child is checked and isinstance(child, InitializerListNode):
                # Its nested lists are part of the value checked with it.
                continue
            if isinstance(child, (ASTNode, list, tuple, dict)):
                visit(child, returned)

    visit(ast, None)
