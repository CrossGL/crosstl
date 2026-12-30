"""What the device code of a CUDA or HIP program uses: its functions, structures and variables.

The importers write a function that no kernel calls too, and one that only the host runs can have constructs that no
target knows. :func:`used_on_device` tells which declarations matter. It runs once
:mod:`.struct_methods` and :mod:`.static_functions` have made the member functions and operators that the program
calls free functions, and named them in the calls. So a call names what it calls, a use of ``+`` on two integers
names no operator of a structure, and a local variable hides the function with its name ([basic.scope.block]).
"""

from __future__ import annotations

import re

from ..common_ast import (
    ASTNode,
    BlockNode,
    DesignatedInitializerNode,
    DoWhileNode,
    EnumNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    RangeForNode,
    StructNode,
    SwitchNode,
    TypeAliasNode,
    VariableNode,
    WhileNode,
)
from .function_templates import template_parameters

__all__ = [
    "TYPE_FIELDS",
    "device_parts",
    "program_items",
    "used_on_device",
    "without_device_qualifiers",
]

_LISTS = ("functions", "kernels", "statements", "structs", "global_variables")
_DEVICE_QUALIFIERS = frozenset({"__device__", "__global__"})
_CONSTANT_QUALIFIERS = frozenset({"constexpr", "consteval"})
# The fields of nodes, and the keys of a HIP parameter, whose text is a type.
TYPE_FIELDS = frozenset(
    {"vtype", "target_type", "return_type", "type", "alias_type", "vector_type"}
)
# The fields whose text declares a name, or names a member or a label.
_NAME_FIELDS = frozenset(
    "name member member_of op operator qualifiers linkage attributes label access".split()
)
_STATEMENTS = (
    IfNode,
    ForNode,
    RangeForNode,
    WhileNode,
    DoWhileNode,
    SwitchNode,
    BlockNode,
)
# The lists of a statement whose declarations its other parts see.
_SHARED_LISTS = frozenset({"init", "condition", "update"})
_PATH = re.compile(r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")


def program_items(program):
    """The functions, structures and variables of ``program``, without templates."""
    for attribute in _LISTS:
        for node in getattr(program, attribute, None) or []:
            if isinstance(node, EnumNode) or not isinstance(
                node, (FunctionNode, StructNode, VariableNode)
            ):
                continue
            if not template_parameters(node):
                yield node


def device_parts(node):
    """The parts of a function, a structure without its functions, or a variable that a target needs."""
    if isinstance(node, FunctionNode):
        return [
            {"return_type": node.return_type},
            node.params,
            getattr(node, "member_initializers", None),
            node.body,
        ]
    if isinstance(node, StructNode):
        return [
            item for item in node.members or [] if not isinstance(item, FunctionNode)
        ]
    return node


def _last(name):
    return str(name).rpartition("::")[2].strip()


def _qualifiers(node):
    return {str(word) for word in getattr(node, "qualifiers", None) or ()}


def without_device_qualifiers(function):
    """The qualifiers of ``function`` but those that put it on the device."""
    return [
        word
        for word in getattr(function, "qualifiers", None) or []
        if str(word) not in _DEVICE_QUALIFIERS
    ]


def _is_kernel(node):
    return type(node).__name__ == "KernelNode" or "__global__" in _qualifiers(node)


def _parameter(parameter):
    if isinstance(parameter, dict):
        return parameter.get("name"), parameter.get("type"), parameter.get("default")
    return (
        getattr(parameter, "name", None),
        getattr(parameter, "vtype", None),
        getattr(parameter, "default_value", None),
    )


class _Uses:
    def __init__(self, program):
        self.items = list(program_items(program))
        self.functions, self.structures, self.variables = {}, {}, {}
        for node in self.items:
            table = self.variables
            if isinstance(node, FunctionNode):
                table = self.functions
            elif isinstance(node, StructNode):
                table = self.structures
            table.setdefault(_last(node.name), []).append(node)
        self.aliases, self.enumerations = {}, set()
        for attribute in ("typedefs", *_LISTS):
            for node in getattr(program, attribute, None) or []:
                if isinstance(node, EnumNode):
                    self.enumerations.add(_last(node.name))
                    continue
                known = [node]
                if isinstance(node, StructNode):
                    known = [
                        *(getattr(node, "member_types", None) or []),
                        *(node.members or []),
                    ]
                for item in known:
                    if isinstance(item, TypeAliasNode):
                        self.aliases.setdefault(_last(item.name), []).append(item)
        # A definition can leave out the qualifiers of its declaration.
        self.declared = {
            self.signature(node)
            for node in self.items
            if isinstance(node, FunctionNode)
            and _DEVICE_QUALIFIERS & _qualifiers(node)
            and not node.body
        }
        self.used, self.pending = {}, []

    @staticmethod
    def signature(function):
        return _last(function.name), tuple(
            "".join(str(_parameter(item)[1]).split()) for item in function.params or []
        )

    def is_on_device(self, function):
        return bool(_DEVICE_QUALIFIERS & _qualifiers(function)) or (
            self.signature(function) in self.declared
        )

    def run(self):
        for node in self.items:
            # Another unit can call a function of the device, but not one that a class defines.
            if isinstance(node, FunctionNode) and (
                _is_kernel(node)
                or getattr(node, "member_of", None) is None
                and self.is_on_device(node)
            ):
                self.use(node)
        while self.pending:
            node = self.pending.pop()
            self.seen = set()
            self.visit(device_parts(node), "", node, [set()])
        return self.used

    def use(self, node):
        if id(node) not in self.used:
            self.used[id(node)] = node
            self.pending.append(node)

    def visit(self, value, field, node, scopes):
        """Follow what ``value`` names, the ``field`` of ``node``, where the names in ``scopes`` are local ones."""
        if isinstance(value, str):
            if value[:1] in ('"', "'"):
                return
            if field in TYPE_FIELDS:
                self.read_type(value, scopes)
            elif field not in _NAME_FIELDS:
                self.read_value(value, scopes)
        elif isinstance(value, dict):
            if value.get("name"):
                scopes[-1].add(str(value["name"]))
            for key, item in value.items():
                self.visit(item, key, value, scopes)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self.visit(item, field, node, scopes)
        elif isinstance(value, ASTNode) and id(value) not in self.seen:
            # A statement can have the same part in two fields.
            self.seen.add(id(value))
            self.visit_node(value, scopes)

    def visit_node(self, node, scopes):
        if isinstance(node, FunctionCallNode):
            if isinstance(node.name, str):
                self.read_value(node.name, scopes, node.args or [])
            else:
                self.visit(node.name, "", node, scopes)
        elif isinstance(node, DesignatedInitializerNode):
            self.visit(node.value, "value", node, scopes)
            return
        elif isinstance(node, RangeForNode):
            self.visit(node.iterable, "iterable", node, scopes)
        inner = scopes
        if isinstance(node, _STATEMENTS):
            inner = [*scopes, set()]
        if hasattr(node, "vtype") and isinstance(getattr(node, "name", None), str):
            inner[-1].add(node.name)
        for field, value in vars(node).items():
            if field == "name" or field == "iterable":
                continue
            shares = inner is scopes or field in _SHARED_LISTS
            if isinstance(value, (list, tuple)) and not shares:
                for item in value if field.endswith("chain") else [value]:
                    self.visit(item, field, node, [*inner, set()])
            else:
                self.visit(value, field, node, inner)

    def read_type(self, text, scopes):
        for match in _PATH.finditer(text):
            for name in re.split(r"\s*::\s*", match[0]):
                self.use_type(name)
        if "[" in text or "<" in text or "(" in text:
            self.read_value(text, scopes)

    def use_type(self, name):
        for node in self.structures.get(name, ()):
            self.use(node)
        # Each alias is followed once.
        for alias in self.aliases.pop(name, ()):
            self.read_type(str(alias.alias_type), [set()])

    def read_value(self, text, scopes, arguments=None):
        for match in _PATH.finditer(text):
            *path, name = re.split(r"\s*::\s*", match[0])
            if not path and any(name in scope for scope in scopes):
                continue
            for part in path:
                self.use_type(part)
            if path and path[-1] in self.enumerations:
                continue
            self.use_type(name)
            for node in self.variables.get(name, ()):
                self.use(node)
            is_called = arguments is not None and match.start() == 0
            for node in self.selected(name, arguments if is_called else None):
                self.use(node)

    def selected(self, name, arguments):
        """The functions ``name`` that device code can mean, with ``arguments`` in a call."""
        found = self.functions.get(name, ())
        if arguments is not None:
            count = len(arguments)
            found = [
                node
                for node in found
                if count <= len(node.params or [])
                and all(_parameter(item)[2] is not None for item in node.params[count:])
            ] or found
        # Device code calls no host function, so an overload for the device is the one that it means.
        able = [
            node
            for node in found
            if self.is_on_device(node) or _CONSTANT_QUALIFIERS & _qualifiers(node)
        ]
        return able or found


def used_on_device(program):
    """The functions, structures and variables that the device code of ``program`` has or uses, by the id of the node."""
    return _Uses(program).run()
