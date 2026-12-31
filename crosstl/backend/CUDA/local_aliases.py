"""The types that the aliases of a CUDA or HIP function stand for, written where the function uses them.

``using W = short; auto f = [](W x) { return x + 1; }; f(a); g(a);`` with a template ``g`` needs functions outside of
the one that declares ``W``: one for the lambda expression and one for the ``g`` of a ``W``. Nothing declares ``W`` there,
or it is another type of the program. An alias is only another name for a type ([dcl.typedef]), and it means the
declaration that is visible at its use ([basic.scope.block]), so :func:`name_local_aliases` writes the type itself.
"""

from __future__ import annotations

import re

from ..common_ast import (
    CaseNode,
    CastNode,
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    StructNode,
    TypeAliasNode,
    VariableNode,
)
from .function_templates import template_parameters
from .record_types import walk

__all__ = ["name_local_aliases"]

# Fields whose text names no type.
_OTHER_NAMES = frozenset(
    "member method op operator qualifiers attributes semantic loop_attribute designators source_location".split()
)
_CV = r"(?:const|volatile)\b"
# A name with the qualifiers around it and what its declarator has behind them.
_USE = re.compile(
    rf"(?P<before>(?:\b{_CV}\s*)*)(?P<name>\b[A-Za-z_]\w*)(?P<behind>(?:\s*{_CV})*)\s*(?P<next>\*|&&?|\[[^\]]*\](?:\s*\[[^\]]*\])*)?"
)
_WORD = re.compile(r"[A-Za-z_]\w*")
_ARRAY = re.compile(r"([^\[\]()]+?)\s*((?:\[[^\[\]]*\]\s*)+)")
_ELABORATED = re.compile(r"\s*(?:struct|class|union|enum)\s+(?=[A-Za-z_])")
_UNKNOWN = re.compile(r"\b(?:decltype|auto|__typeof__)\b|[({]|\b(?:struct|union)\s*$")
_LIBRARY = re.compile(r"\s*(?:::\s*)?cub\s*::")


def name_local_aliases(program):
    """Replace the aliases that functions of ``program`` declare by their types, where a name could be misread.

    That is so with lambda expressions and templates, whose functions are written elsewhere, in member functions, and
    where a name stands for more than one type. Other aliases keep their name in the output.
    """
    fields = ("functions", "kernels", "statements", "structs")
    items = [item for name in fields for item in getattr(program, name, None) or []]
    templates = {
        str(function.name)
        for item in items
        for function in _functions(item)
        if template_parameters(function)
    }
    types = {
        str(item.name)
        for item in [*items, *(getattr(program, "typedefs", None) or [])]
        if isinstance(item, (EnumNode, StructNode, TypeAliasNode))
    }
    for item in items:
        for function in _functions(item):
            nodes = list(walk(getattr(function, "body", None)))
            aliases = [node for node in nodes if isinstance(node, TypeAliasNode)]
            # ``using Scan = cub::BlockScan<int, 64>;`` is read together with its uses later on.
            if not aliases or any(_LIBRARY.match(str(a.alias_type)) for a in aliases):
                continue
            if isinstance(item, StructNode) or _can_mislead(nodes, templates, types):
                _Aliases().run(function)


def _can_mislead(nodes, templates, types):
    """Whether one of the aliases among the ``nodes`` of a function is used in another one, or has a name twice."""
    names = set()
    for node in nodes:
        if isinstance(node, (EnumNode, StructNode, TypeAliasNode)):
            if node.name in names or node.name in types:
                return True
            names.add(node.name)
    for node in nodes:
        if isinstance(node, FunctionCallNode):
            called = str(getattr(node.name, "member", node.name)).partition("<")[0]
            if called == "lambda" or called in templates:
                return True
        for value in vars(node).values():
            for text in value if isinstance(value, list) else (value,):
                if (
                    isinstance(text, str)
                    and "<" in text
                    and not names.isdisjoint(_WORD.findall(text.partition("<")[2]))
                ):
                    return True
    return False


def _functions(item):
    if isinstance(item, FunctionNode):
        yield item
    fields = (
        "members",
        "methods",
        "static_methods",
        "constructors",
        "method_templates",
    )
    for field in fields:
        for member in getattr(item, field, None) or []:
            if isinstance(member, FunctionNode):
                yield member


def _outer_pointer(text):
    """The ``*``, ``&`` or ``&&`` that ``text`` ends with, apart from qualifiers."""
    match = re.search(rf"(\*|&&?)(?:\s*{_CV})*\s*$", text)
    return match[1] if match else ""


class _Aliases:
    def __init__(self):
        self.visited = set()
        # The aliases with a known type, and those that a use still needs.
        self.replaced, self.needed = {}, set()

    def run(self, function):
        function.body = self.visit(function.body, {})
        for node in [function, *walk(function.body)]:
            for value in vars(node).values():
                if isinstance(value, list):
                    value[:] = [
                        item
                        for item in value
                        if id(item) not in self.replaced or id(item) in self.needed
                    ]

    def visit(self, value, scope):
        """``value`` with the types that the aliases in ``scope`` stand for; its declarations are added to ``scope``."""
        if isinstance(value, str):
            return self.written(value, scope)
        if isinstance(value, tuple):
            return tuple(self.visit(item, scope) for item in value)
        if isinstance(value, dict):
            for key, item in value.items():
                if key != "name":
                    value[key] = self.visit(item, scope)
            return value
        if id(value) in self.visited:
            return value
        if isinstance(value, list):
            self.visited.add(id(value))
            for index, item in enumerate(value):
                # A list in a list of statements is a block.
                value[index] = self.visit(
                    item, dict(scope) if isinstance(item, list) else scope
                )
        elif hasattr(value, "__dict__"):
            self.visited.add(id(value))
            return self.visit_node(value, scope)
        return value

    def visit_node(self, node, scope):
        if isinstance(node, TypeAliasNode):
            self.declare(node, scope)
            return node
        # The labels of a ``switch`` open no block, and a variable is visible until the one around it ends.
        shares = isinstance(node, (VariableNode, CaseNode))
        inner = scope if shares else dict(scope)
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            made = self.converted(node, scope)
            if made is not None:
                return made
        for field, value in list(vars(node).items()):
            if field in _OTHER_NAMES or (
                field == "name" and not isinstance(node, FunctionCallNode)
            ):
                continue
            is_block = field.endswith(("body", "statements")) and not shares
            setattr(node, field, self.visit(value, dict(inner) if is_block else inner))
            if field == "vtype" and isinstance(getattr(node, "name", None), str):
                # The name of a variable hides an alias from its declarator on.
                inner.pop(node.name, None)
        if isinstance(node, (StructNode, EnumNode)):
            scope.pop(str(node.name), None)
        return node

    def declare(self, alias, scope):
        name = str(alias.name)
        text = self.written(str(alias.alias_type), scope)
        alias.alias_type = text
        text = _ELABORATED.sub("", text).strip()
        sizes = getattr(alias, "array_sizes", None) or ()
        text += "".join(f"[{size}]" for size in sizes)
        is_known = (
            not getattr(alias, "declarator_type_suffix", "")
            and not getattr(alias, "template_parameters", None)
            and text != name
            and not _UNKNOWN.search(re.sub(r"\[[^\]]*\]", "", text))
        )
        if is_known:
            scope[name] = (text, alias)
            self.replaced[id(alias)] = alias
        else:
            scope.pop(name, None)

    def converted(self, call, scope):
        """The cast that ``W(x)`` or ``W{x}`` is for an alias of a type whose spelling is no single name, or ``None``."""
        found = scope.get(call.name.strip())
        if found is None or _WORD.fullmatch(found[0]) or len(call.args or ()) > 1:
            return None
        if "<" in found[0] or "[" in found[0] or "::" in found[0]:
            return None
        value = self.visit(call.args[0], scope) if call.args else "0"
        return CastNode(found[0], value)

    def written(self, text, scope):
        """``text`` with the types for the aliases of ``scope`` in it."""
        if not scope or text[:1] in ('"', "'"):
            return text

        def replaced(match):
            before = text[: match.start("name")].rstrip()
            if match["name"] not in scope or before.endswith((".", "->", "::")):
                return match[0]
            kind, alias = scope[match["name"]]
            qualifiers = [
                *_WORD.findall(match["before"]),
                *_WORD.findall(match["behind"]),
            ]
            behind = match["next"] or ""
            made = self.combined(kind, qualifiers, behind)
            if made is None:
                self.needed.add(id(alias))
                return match[0]
            return made + (" " if match[0].endswith(" ") else "")

        return _USE.sub(replaced, text)

    @staticmethod
    def combined(kind, qualifiers, behind):
        """The type ``kind`` with ``qualifiers`` and the declarator ``behind`` it, or ``None`` if it has no spelling here."""
        array = _ARRAY.fullmatch(kind)
        if array is not None:
            element = _Aliases.combined(array[1], qualifiers, "")
            if behind == "&":
                return f"{element} & {array[2].strip()}"
            if behind and not behind.startswith("["):
                return None
            return f"{element}{behind}{array[2].strip()}"
        outer = _outer_pointer(kind)
        if outer.startswith("&"):
            # A reference has no qualifiers, and a reference to a reference is one ([dcl.ref]).
            if behind == "&":
                return f"{kind.rstrip('& ')} &"
            return None if behind[:1] in ("*", "[") else kind
        missing = [
            word
            for word in dict.fromkeys(qualifiers)
            if word not in _WORD.findall(kind.rpartition("*")[2] if outer else kind)
        ]
        if outer:
            made = " ".join([kind, *missing])
        else:
            made = " ".join([*missing, kind])
        return (
            made if not behind else f"{made}{'' if behind[0] == '[' else ' '}{behind}"
        )
