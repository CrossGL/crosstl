"""One type for each local name of a CUDA or HIP function.

C++ lets the blocks of a function declare the same name with different types: ``hit_record t`` in a loop and ``float t``
behind it. The passes of the importers that look up types know a function's locals by name only, so they could not tell
the type of ``t`` and left ``t * v`` with an operator of the program unread. :func:`separate_local_types` runs before
them and gives each later declaration with another type a name of its own.

A template argument may name a constant of a block, ``constexpr bool last = true; step<last>(x);``. The importers look its
value up by name as well, so constants with one name and several values are told apart in the same way.

A local of a member function that is called like a member hides it. The member functions become free functions that
name the receiver's members, so such a local gets a name of its own as well.
"""

from __future__ import annotations

import re

from ..common_ast import (
    FunctionCallNode,
    FunctionNode,
    StructNode,
    VariableNode,
)
from .function_templates import template_parameters
from .keyword_renames import source_identifier_names
from .record_types import parameter_name, parameter_type, walk

__all__ = ["separate_local_types"]

_NAME = re.compile(r"[A-Za-z_]\w*")
_EXTENTS = re.compile(r"\[[^\[\]]*\]")
# Fields whose text names no variable.
_OTHER_NAMES = frozenset(
    {
        "member",
        "method",
        "op",
        "operator",
        "qualifiers",
        "attributes",
        "semantic",
        "loop_attribute",
        "designators",
        "source_location",
    }
)
_TYPES = frozenset({"vtype", "target_type"})


def separate_local_types(program):
    """Rename the locals of ``program`` that share their name with one of another type in the same function.

    Only names that one of the declarations gives to a structure count, whose operators need reading, names in the
    arguments of a call that takes a template, and constants that a template argument names.
    """
    templates = {
        str(function.name)
        for field in ("functions", "kernels", "statements", "structs")
        for item in getattr(program, field, None) or []
        for function in _functions(item)
        if template_parameters(function)
    }
    records = {
        str(item.name)
        for field in ("structs", "statements")
        for item in getattr(program, field, None) or []
        if isinstance(item, StructNode)
    }
    used = None
    for field in ("functions", "kernels", "statements", "structs"):
        for item in getattr(program, field, None) or []:
            members = _member_names(item) if isinstance(item, StructNode) else set()
            for function in _functions(item):
                hidden = members & _local_names(function)
                constants = _shared_constants(function)
                names = _shared_names(function, records, templates)
                names |= hidden | constants
                if names:
                    used = (
                        set(source_identifier_names(program)) if used is None else used
                    )
                    _Scopes(function, names, used, hidden, constants).run()


def _functions(item):
    if isinstance(item, FunctionNode):
        yield item
    for field in ("members", "methods"):
        for member in getattr(item, field, None) or []:
            if isinstance(member, FunctionNode):
                yield member


def _member_names(struct):
    """The names of the data members and the member functions of ``struct``."""
    return {
        str(getattr(member, "name", None))
        for field in ("members", "methods")
        for member in getattr(struct, field, None) or []
    }


def _local_names(function):
    return {
        node.name for node in walk(getattr(function, "body", None)) if _declares(node)
    }


def _declares(node):
    return hasattr(node, "vtype") and isinstance(getattr(node, "name", None), str)


def _shared_names(function, records, templates):
    """The names that ``function`` declares with several types, if one is among ``records`` or a call of one of
    ``templates`` names it."""
    types = {}
    for parameter in getattr(function, "params", None) or []:
        types.setdefault(parameter_name(parameter), set()).add(
            str(parameter_type(parameter))
        )
    for node in walk(getattr(function, "body", None)):
        if _declares(node):
            types.setdefault(node.name, set()).add(str(node.vtype))
    shared = {name for name, given in types.items() if name and len(given) > 1}
    if not shared:
        return shared
    passed = {
        name
        for node in walk(function.body)
        if isinstance(node, FunctionCallNode) and _callee(node) in templates
        for name in source_identifier_names(node.args)
    }
    return {
        name
        for name in shared
        if name in passed
        or not records.isdisjoint(_NAME.findall(" ".join(types[name])))
    }


def _callee(call):
    """The name in front of the template arguments of ``call``."""
    return str(call.name).partition("<")[0].strip()


def _shared_constants(function):
    """The names that ``function`` gives to several constants and writes between the brackets of a template."""
    given = {}
    for node in walk(getattr(function, "body", None)):
        if _declares(node):
            given.setdefault(node.name, []).append(node)
    shared = {
        name
        for name, nodes in given.items()
        if len({_constant(node) for node in nodes}) > 1
        and any("constexpr" in (_qualifiers(node)) for node in nodes)
    }
    if not shared:
        return shared
    named = set()
    for node in walk(function.body):
        for text in vars(node).values():
            if isinstance(text, str) and "<" in text:
                named.update(_NAME.findall(text[text.index("<") :]))
    return shared & named


def _qualifiers(node):
    return getattr(node, "qualifiers", None) or []


def _constant(node):
    """What tells the constant that ``node`` declares from others: its value, where that is one word."""
    value = getattr(node, "value", None)
    return value if isinstance(value, str) else id(node)


class _Scopes:
    """The names that the declarations of one function get, block by block."""

    def __init__(
        self, function, names, used, hidden=frozenset(), constants=frozenset()
    ):
        self.function = function
        self.names = names
        self.used = used
        self.constants = constants
        # The type (and value) of the declaration that keeps each name. None may keep that of a member.
        self.kept = dict.fromkeys(hidden)
        self.visited = set()

    def run(self):
        for parameter in getattr(self.function, "params", None) or []:
            self.kept[parameter_name(parameter)] = str(parameter_type(parameter))
        self.function.body = self.visit(self.function.body, {})

    def declare(self, node, scope):
        if node.name not in self.names:
            return
        kind = str(node.vtype)
        if node.name in self.constants:
            kind = (kind, _constant(node))
        if self.kept.setdefault(node.name, kind) == kind:
            scope.pop(node.name, None)
            return
        number = 2
        while f"{node.name}_{number}" in self.used:
            number += 1
        renamed = f"{node.name}_{number}"
        self.used.add(renamed)
        scope[node.name] = renamed
        node.name = renamed

    def visit(self, value, scope):
        """``value`` with the names of ``scope``, to which the declarations in a statement list are added."""
        if isinstance(value, str):
            return self.renamed(value, scope)
        if isinstance(value, tuple):
            return tuple(self.visit(item, dict(scope)) for item in value)
        if id(value) in self.visited:
            return value
        if isinstance(value, list):
            self.visited.add(id(value))
            for index, item in enumerate(value):
                value[index] = self.visit(item, scope)
        elif hasattr(value, "__dict__"):
            self.visited.add(id(value))
            self.visit_node(value, scope)
        return value

    def visit_node(self, node, scope):
        # The names of a variable last until its block ends, the ones of any other statement as long as it does.
        inner = scope if isinstance(node, VariableNode) else dict(scope)
        is_loop_variable = _declares(node) and not isinstance(node, VariableNode)
        for field, value in list(vars(node).items()):
            if field in _OTHER_NAMES or (field == "name" and _declares(node)):
                continue
            if field in _TYPES:
                text = _EXTENTS.sub(
                    lambda found: self.renamed(found[0], inner), str(value)
                )
                if text != str(value):
                    setattr(node, field, text)
                continue
            if field == "name" and not isinstance(node, FunctionCallNode):
                continue
            if is_loop_variable and field == "body":
                self.declare(node, inner)
            block = dict(inner) if field.endswith(("body", "statements")) else inner
            setattr(node, field, self.visit(value, block))
        if isinstance(node, VariableNode):
            self.declare(node, scope)

    @staticmethod
    def renamed(text, scope):
        if not scope or text[:1] in ('"', "'"):
            return text

        def replaced(found):
            before = text[: found.start()].rstrip()
            if before.endswith((".", "->", "::")):
                return found[0]
            return scope[found[0]] if found[0] in scope else found[0]

        return _NAME.sub(replaced, text)
