"""Slang classes, ``new``, and the options of an enumeration named without it.

An object that only one variable refers to is a structure in that variable, and a function that takes the object gets it
as ``inout``. A second reference to one object would need memory with an address, so it is refused.
"""

from __future__ import annotations

from .slang_object_nodes import ObjectProblem, nodes_below
from .SlangAst import (
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    ReturnNode,
    StructNode,
    VariableNode,
)

__all__ = ["NewNode", "lower_classes", "name_enum_options"]


class NewNode(FunctionCallNode):
    """``new C(arguments)``."""


def _functions(ast):
    return [item for item in nodes_below(_roots(ast)) if isinstance(item, FunctionNode)]


def _roots(ast):
    return [value for value in vars(ast).values() if isinstance(value, list)]


def lower_classes(ast):
    classes = {
        item.name: item
        for item in nodes_below(_roots(ast))
        if isinstance(item, StructNode) and getattr(item, "is_class", False)
    }
    if not classes:
        return
    for function in _functions(ast):
        objects = set()
        for parameter in function.params:
            if str(parameter.vtype) in classes:
                objects.add(parameter.name)
                if not {"inout", "out"} & set(parameter.qualifiers or []):
                    parameter.qualifiers = [*(parameter.qualifiers or []), "inout"]
        for node in nodes_below(function.body):
            if isinstance(node, VariableNode) and str(node.vtype) in classes:
                objects.add(node.name)
        for node in nodes_below(function.body):
            if isinstance(node, AssignmentNode) and _names_object(node.right, objects):
                raise ObjectProblem(
                    f"a second reference to the object '{node.right.name}' of a class"
                )
            if isinstance(node, ReturnNode) and _names_object(
                node.value, {item.name for item in function.params} & objects
            ):
                raise ObjectProblem(
                    f"a function that returns the object '{node.value.name}' it was given"
                )
    for node in nodes_below(_roots(ast)):
        if isinstance(node, NewNode):
            struct = classes.get(str(node.name))
            has_constructor = any(
                item.name == "__init" for item in getattr(struct, "methods", None) or []
            )
            has_values = any(
                getattr(item, "value", None) is not None
                for item in getattr(struct, "members", None) or []
            )
            node.__class__ = FunctionCallNode
            if struct and not (node.args or has_constructor or has_values):
                # ``(C)0``
                vars(node).clear()
                node.__class__ = CastNode
                node.__init__(struct.name, "0")


def _names_object(node, objects):
    return isinstance(node, VariableNode) and not node.vtype and node.name in objects


def name_enum_options(ast):
    """Write ``Red`` as ``Color::Red`` where nothing else of the module has the name ``Red``."""
    options = {}
    for enum in getattr(ast, "enums", None) or []:
        if getattr(enum, "kind", None) is None and enum.name:
            for option, *_ in enum.members:
                options.setdefault(option, []).append(enum.name)
    options = {name: owners[0] for name, owners in options.items() if len(owners) == 1}
    if not options:
        return
    nodes = list(nodes_below(_roots(ast)))
    for node in nodes:
        name = getattr(node, "name", None)
        is_use = isinstance(node, VariableNode) and not node.vtype
        if isinstance(name, str) and not is_use:
            options.pop(name, None)
    for node in nodes:
        if isinstance(node, VariableNode) and not node.vtype and node.name in options:
            node.name = f"{options[node.name]}::{node.name}"
