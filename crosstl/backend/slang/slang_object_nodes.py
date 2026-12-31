"""What the steps of :mod:`.slang_object_import` share: walks over the syntax tree and generic parameters."""

from __future__ import annotations

from ..import_refusals import SlangImportRefused
from .slang_type_names import (
    literal_type,
    split_arguments,
    substitute,
)
from .SlangAst import (
    ASTNode,
    FunctionNode,
    MethodCallNode,
    VariableNode,
)

SKIPPED_FIELDS = frozenset(
    {"member", "method", "operator", "op", "register", "registers", "semantic"}
)


class ObjectProblem(SlangImportRefused):
    """A structure member or generic use that has no CrossGL form."""

    def __init__(self, problem):
        super().__init__([f"{problem} has no CrossGL form"])


def texts(node, seen):
    """Every type or name text below ``node``."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from texts(item, seen)
    elif isinstance(node, dict):
        for item in node.values():
            yield from texts(item, seen)
    elif isinstance(node, ASTNode) and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, MethodCallNode):
            yield str(node.method)
        for field, value in vars(node).items():
            if field not in SKIPPED_FIELDS:
                yield from texts(value, seen)


def is_static(node) -> bool:
    return "static" in (getattr(node, "qualifiers", None) or [])


def reference(name):
    return VariableNode("", name)


class GenericParameter:
    """One generic parameter: its name, whether it is a value, its default and its bounds."""

    def __init__(self, text):
        declaration, _, default = text.partition("=")
        name, _, bound = declaration.partition(":")
        words = name.split()
        self.variadic = "each" in words
        words = [word for word in words if word != "each"]
        self.is_value = len(words) == 2
        self.name = words[-1]
        self.default = default.strip() or None
        self.bounds = [item.strip() for item in bound.split("&") if item.strip()]


def generic_parameters_of(node):
    text = str(getattr(node, "generic_parameters", None) or "").strip()
    return (
        [GenericParameter(item) for item in split_arguments(text[1:-1])] if text else []
    )


def node_name(node):
    return node.name if isinstance(node, VariableNode) else None


def nodes_below(node):
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from nodes_below(item)
    elif isinstance(node, ASTNode):
        yield node
        for value in vars(node).values():
            if isinstance(value, (ASTNode, list, tuple)):
                yield from nodes_below(value)
            elif isinstance(value, dict):
                # The accessors of a property.
                yield from nodes_below(list(value.values()))


def rename(node, old, new):
    for item in nodes_below(node):
        if isinstance(item, VariableNode) and item.name == old:
            item.name = new


def map_texts(node, rewrite, seen):
    """Replace each text below ``node`` in place, except the names of members and operators."""
    if isinstance(node, list):
        if id(node) in seen:
            return
        seen.add(id(node))
        for index, item in enumerate(node):
            if isinstance(item, str):
                node[index] = rewrite(item)
            else:
                map_texts(item, rewrite, seen)
    elif isinstance(node, dict):
        for item in node.values():
            map_texts(item, rewrite, seen)
    elif isinstance(node, ASTNode):
        if id(node) in seen:
            return
        seen.add(id(node))
        for field, value in vars(node).items():
            if field == "method" and "<" in str(value):
                name, bracket, arguments = value.partition("<")
                node.method = f"{name}{bracket}{rewrite(arguments[:-1])}>"
            if field in SKIPPED_FIELDS:
                continue
            if isinstance(value, str):
                setattr(node, field, rewrite(value))
            else:
                map_texts(value, rewrite, seen)


class Substitution:
    """Generic parameters replaced below a node; a value parameter's name becomes its value."""

    def __init__(self, values):
        self.values = values

    def apply(self, node):
        def rewrite(text):
            return (
                text
                if literal_type(text) or '"' in text
                else substitute(text, self.values)
            )

        map_texts(node, rewrite, set())
        return node


def plain_function(return_type, name, parameters, body, qualifiers=None):
    """A function declared here rather than by the source."""
    made = FunctionNode(return_type, name, parameters, body, qualifiers=qualifiers)
    made.generic_parameters = None
    made.generic_constraints = []
    made.is_generic = False
    made.is_declaration = False
    return made
