"""What the device code of a CUDA or HIP program uses: its functions, structures and variables.

The importers write a function that no kernel calls too, and one that only the host runs can have constructs that no
target knows. :func:`used_on_device` tells which declarations matter. It runs once
:mod:`.struct_methods` and :mod:`.static_functions` have made the member functions and operators that the program
calls free functions, and named them in the calls. So a call names what it calls, a use of ``+`` on two integers
names no operator of a structure, and a local variable or type hides what the program declares with its name
([basic.scope.block]). Where several functions have the name of a call, its arguments tell which one it means
(:mod:`.overload_ranks`).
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
    MemberAccessNode,
    RangeForNode,
    StructNode,
    SwitchNode,
    TypeAliasNode,
    VariableNode,
    WhileNode,
)
from .deduced_types import DeducedTypes
from .function_templates import template_parameters
from .overload_ranks import OverloadRanks, argument_kind
from .type_spellings import type_spelling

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
    FunctionNode,
)
# The lists of a statement whose declarations its other parts see.
_SHARED_LISTS = frozenset({"init", "condition", "update"})
# A name with its scopes, without the words that can stand in front of it.
_PATH = re.compile(
    r"(?:::\s*)?\b(?!(?:const|volatile|struct|class|enum|union|typename)\b)[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*"
)
_HELD = re.compile(r"[<(\[]")
# How many aliases may name each other in turn.
_ALIAS_DEPTH = 32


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


def _member_types(structure):
    """The aliases, structures and enumerations that ``structure`` declares."""
    return [
        item
        for item in [
            *(getattr(structure, "member_types", None) or []),
            *(structure.members or []),
        ]
        if isinstance(item, (TypeAliasNode, StructNode, EnumNode))
    ]


def _constant(node, vtype):
    """``vtype`` for the variable ``node``, which is ``const`` with ``constexpr`` too."""
    if vtype is None or vtype.reference or "constexpr" not in _qualifiers(node):
        return vtype
    return vtype.with_outer(vtype.outer | {"const"})


def _base_name(base):
    return str(base["type"] if isinstance(base, dict) else base)


class _Value:
    """A local variable, parameter or enumerator, with its type where that is known."""

    def __init__(self, vtype=None, is_enumerator=False):
        self.vtype, self.is_enumerator = vtype, is_enumerator


class _Type:
    """A type that hides others with its name: an alias, or a structure or enumeration in a function or a structure."""

    def __init__(self, vtype=None, uses=(), members=None):
        # What the alias stands for, and what a use of it uses in turn.
        self.vtype, self.uses = vtype, list(uses)
        # The types that a structure declares, by their names.
        self.members = members or {}


class _ScopedTypes(DeducedTypes):
    """The types that expressions give to variables, where names mean what they do at the place of the walk of ``uses``."""

    def __init__(self, uses):
        super().__init__(uses.types, None)
        self.uses = uses

    def declared(self, node, function):
        return self.types.type_of(node, function)

    def spelled(self, vtype, function):
        return self.uses.spelled(vtype, self.uses.current)

    def value(self, node, function):
        if isinstance(node, str) and self.uses.is_enumerator(node.strip()):
            return self.spelled(self.declared(node, function), function), "prvalue"
        kind = getattr(node, "requalified_type", None)
        if kind is not None:
            return self.result(self.spelled(kind, function))
        return super().value(node, function)

    def object_type(self, item, function):
        """The type, without a reference, of what the variable ``item`` with a type from its initializer names."""
        given = type_spelling(item.vtype)
        whole = str(item.vtype) == "decltype(auto)"
        if not whole and (given is None or given.pointers or not given.reference):
            return self.initialized(item, function)
        # A reference to an array names the array.
        vtype, _category = self.value(item.value, function)
        if whole and isinstance(item.value, MemberAccessNode):
            # ``v.x`` has the type of the member and ``(v.x)`` the qualifiers of ``v`` too. The tree is the same.
            member = self.spelled(self.types.type_of(item.value, function), function)
            return vtype if member and vtype == member.plain() else None
        if vtype is None or whole:
            return vtype
        return vtype.with_outer(vtype.outer | given.outer)


class _Uses:
    def __init__(self, program, types):
        self.types = types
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
        # The aliases that structures declare, and the scopes of the structures.
        self.member_aliases, self.scopes = {}, {}
        self.ranks = OverloadRanks(
            types.members, types.canonical, lambda text: self.type_name(text, [])
        )
        self.overloaded = any(len(found) > 1 for found in self.functions.values())
        self.wanted, self.chosen, self.able = {}, {}, {}
        self.current, self.followed, self.resolving = [], set(), 0
        self.deduced = _ScopedTypes(self)
        for attribute in ("typedefs", *_LISTS):
            for node in getattr(program, attribute, None) or []:
                if isinstance(node, EnumNode):
                    self.enumerations.add(_last(node.name))
                    self.ranks.add_enumeration(node)
                    types.add_enumeration(node)
                elif isinstance(node, StructNode):
                    for item in _member_types(node):
                        if isinstance(item, TypeAliasNode):
                            self.member_aliases.setdefault(_last(item.name), []).append(
                                (item, node)
                            )
                elif isinstance(node, TypeAliasNode):
                    self.aliases.setdefault(_last(node.name), []).append(node)
        # A definition can leave out the qualifiers of its declaration.
        self.declared = {}
        for node in self.items:
            if isinstance(node, FunctionNode) and not node.body:
                known = self.declared.setdefault(self.signature(node), set())
                known |= _qualifiers(node)
        self.used, self.pending = {}, []

    @staticmethod
    def signature(function):
        return _last(function.name), tuple(
            "".join(str(_parameter(item)[1]).split()) for item in function.params or []
        )

    def is_on_device(self, function):
        own = _qualifiers(function)
        if _DEVICE_QUALIFIERS & own:
            return True
        declared = self.declared.get(self.signature(function), frozenset())
        # A function for the host can have the parameters of another one for the device.
        return bool(_DEVICE_QUALIFIERS & declared) and (
            "__host__" not in own or "__host__" in declared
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
        self.types.names = self
        try:
            while self.pending:
                node = self.pending.pop()
                owner = node.name if isinstance(node, StructNode) else None
                owner = getattr(node, "member_of", None) or owner
                self.seen, self.function = set(), node
                self.visit(device_parts(node), "", node, [self.members_of(owner), {}])
        finally:
            self.types.names = None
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
            for key, item in value.items():
                self.visit(item, key, value, scopes)
            if value.get("name"):
                self.declare(value["name"], value.get("type"), scopes)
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
        elif isinstance(node, TypeAliasNode):
            self.visit(getattr(node, "array_sizes", None), "", node, scopes)
            scopes[-1][str(node.name)] = self.alias(node, scopes)
            return
        elif isinstance(node, EnumNode):
            self.visit_enumeration(node, scopes)
            return
        inner = scopes
        if isinstance(node, StructNode):
            inner = [*scopes, {}]
            scopes[-1][str(node.name)] = _Type(members=inner[-1])
        elif isinstance(node, _STATEMENTS):
            inner = [*scopes, {}]
        if hasattr(node, "vtype") and isinstance(getattr(node, "name", None), str):
            # The type is read before the name hides one, as in ``H H;``.
            self.visit(node.vtype, "vtype", node, inner)
            self.declare(node.name, node.vtype, inner, node)
        for field, value in vars(node).items():
            if field in ("name", "iterable", "vtype"):
                continue
            shares = inner is scopes or field in _SHARED_LISTS
            if isinstance(value, (list, tuple)) and not shares:
                for item in value if field.endswith("chain") else [value]:
                    self.visit(item, field, node, [*inner, {}])
            else:
                self.visit(value, field, node, inner)

    def visit_enumeration(self, node, scopes):
        name = str(node.name or "")
        if name:
            underlying = getattr(node, "underlying_type", None)
            self.ranks.add_enumeration(node, self.type_name(underlying, scopes))
            scopes[-1][name] = _Type(name)
        for member in node.members or ():
            item, value = (
                member if isinstance(member, (list, tuple)) else (member, None)
            )
            self.visit(value, "value", node, scopes)
            if not getattr(node, "is_scoped", False):
                scopes[-1][str(item)] = _Value(
                    type_spelling(name or "int"), is_enumerator=True
                )

    def declare(self, name, vtype, scopes, node=None):
        """Let the variable ``name`` hide others, with the type that it has for a call."""
        name = str(name)
        scopes[-1][name] = _Value()
        if not self.overloaded:
            return
        text = str(vtype)
        if text == "decltype(auto)" or "auto" in text.split():
            if getattr(node, "value", None) is None:
                return
            self.current = scopes
            if (
                argument_kind(node.value, self.is_variable, self.is_enumerator)
                == "null"
            ):
                declared = str(node.vtype).replace("decltype(auto)", "auto")
                text = re.sub(r"\bauto\b", "std::nullptr_t", declared)
            else:
                text = self.deduced.object_type(node, self.function)
        scopes[-1][name] = _Value(_constant(node, self.spelled(text, scopes)))

    def alias(self, node, scopes):
        """The local type that the alias ``node`` declares. Only a use of it is one of the type that it names."""
        text = str(node.alias_type)
        uses = []
        if _HELD.search(text):
            self.read_type(text, scopes)
        else:
            uses = [
                self.meaning(match, scopes, types_only=True)
                for match in _PATH.finditer(text)
            ]
        return _Type(self.alias_target(node, scopes), uses)

    def alias_target(self, node, scopes):
        """What the alias ``node`` in ``scopes`` stands for, or ``None`` when that is not known."""
        if (
            not self.overloaded
            or template_parameters(node)
            or getattr(node, "declarator_type_suffix", "")
            or getattr(node, "array_sizes", None)
        ):
            return None
        found = self.spelled(node.alias_type, scopes)
        return None if found is None else str(found)

    def spelled(self, text, scopes):
        """The parts of the type ``text``, with what the aliases in it stand for, or ``None``."""
        if text is None or "decltype" in str(text):
            return None
        found = type_spelling(text, lambda name: self.stands_for(name, scopes))
        return None if found is None or found.name == "auto" else found

    def type_name(self, text, scopes):
        """The name of the type ``text``, which is no pointer or reference, or ``None``."""
        found = self.spelled(text, scopes)
        return None if found is None else found.name

    def stands_for(self, name, scopes):
        match = _PATH.fullmatch(name)
        if match is None:
            return name
        found, path = self.meaning(match, scopes, types_only=True)
        if found is not None:
            return found.vtype or "auto"
        aliases = self.aliases.get(path[-1], ())
        if not aliases:
            is_member = path[-1] in self.member_aliases
            return "auto" if is_member else name.removeprefix("::").strip()
        if len(aliases) > 1 or len(path) > 1:
            return "auto"
        if self.resolving > _ALIAS_DEPTH:
            return "auto"
        self.resolving += 1
        try:
            return self.alias_target(aliases[0], []) or "auto"
        finally:
            self.resolving -= 1

    def local(self, name):
        """What ``name`` is in the function at the place of the walk, or ``None``."""
        return next(
            (item[name] for item in reversed(self.current) if name in item), None
        )

    def is_variable(self, name):
        found = self.local(name)
        if found is not None:
            return isinstance(found, _Value) and not found.is_enumerator
        return name in self.variables

    def is_enumerator(self, name):
        found = self.local(name)
        if found is not None:
            return isinstance(found, _Value) and found.is_enumerator
        return name in self.types.enumerators

    def variable_type(self, name):
        """The type of the variable ``name`` at the place of the walk, or ``None``; for ``types``."""
        found = self.local(name)
        if found is not None:
            known = isinstance(found, _Value) and found.vtype
            return str(known) if known else None
        found = self.variables.get(name, ())
        if len(found) != 1 or "auto" in str(found[0].vtype).split():
            return None
        found = _constant(found[0], self.spelled(found[0].vtype, []))
        return None if found is None else str(found)

    def plain_type(self, text):
        """The type ``text`` at the place of the walk without aliases, or ``None``; for ``types``."""
        found = self.spelled(text, self.current)
        return None if found is None else str(found)

    def members_of(self, name):
        """The types that the structure ``name`` declares or has from its bases, by their names."""
        found = self.structures.get(_last(name), ()) if name else ()
        if len(found) != 1:
            return {}
        node = found[0]
        if id(node) not in self.scopes:
            scope = self.scopes[id(node)] = {}
            bases = getattr(node, "flattened_bases", None) or []
            names = [_base_name(base) for base in getattr(node, "base_classes", ())]
            for base in names:
                scope.update(self.members_of(base))
            for item in [
                *(member for base in bases for member in _member_types(base)),
                *_member_types(node),
            ]:
                if isinstance(item, TypeAliasNode):
                    scope[str(item.name)] = self.alias(item, [scope])
                else:
                    scope[str(item.name)] = _Type()
        return self.scopes[id(node)]

    def meaning(self, match, scopes, types_only=False):
        """``(the local type or variable, the path)`` that the name ``match`` means, ``None`` for one of the program."""
        text = match[0]
        path = [part.strip() for part in text.split("::")]
        if not path[0]:
            # ``S<3>::type`` is no name of the program, but which one is not known here.
            return None, path[1:]
        found = None
        for scope in reversed(scopes):
            item = scope.get(path[0])
            # Only types and namespaces count in front of ``::`` ([basic.lookup.qual]).
            if item is not None and not (
                (types_only or len(path) > 1) and isinstance(item, _Value)
            ):
                found = item
                break
        if found is None and len(path) > 1:
            found = _Type(members=self.members_of(path[0]))
            if path[1] not in found.members:
                return None, path
        for part in path[1:]:
            members = found.members
            if not members and found.vtype:
                members = self.members_of(found.vtype)
            if part not in members:
                return None, path
            found = members[part]
        return found, path

    def follow(self, meaning):
        """Use what a name of a type stands for."""
        found, path = meaning
        for part in path[:-1]:
            self.use_type(part)
        if found is None:
            self.use_type(path[-1])
        elif isinstance(found, _Type):
            # Each alias is followed once.
            uses, found.uses = found.uses, []
            for item in uses:
                self.follow(item)

    def read_type(self, text, scopes):
        if _HELD.search(text):
            self.read_value(text, scopes)
            return
        for match in _PATH.finditer(text):
            self.follow(self.meaning(match, scopes, types_only=True))

    def use_type(self, name):
        for node in self.structures.get(name, ()):
            self.use(node)
        aliases = self.aliases.get(name, ())
        for alias in aliases:
            if id(alias) not in self.followed:
                self.followed.add(id(alias))
                self.read_type(str(alias.alias_type), [])
        if aliases or name in self.structures:
            return
        # The structure of the alias is not known.
        for alias, _node in self.member_aliases.get(name, ()):
            if id(alias) not in self.followed:
                self.followed.add(id(alias))
                self.read_type(str(alias.alias_type), [])

    def read_value(self, text, scopes, arguments=None):
        for match in _PATH.finditer(text):
            found, path = self.meaning(match, scopes)
            self.follow((found, path))
            if found is not None or len(path) > 1 and path[-2] in self.enumerations:
                continue
            name = path[-1]
            for node in self.variables.get(name, ()):
                self.use(node)
            is_called = arguments is not None and match.start() == 0
            for node in self.selected(name, arguments if is_called else None, scopes):
                self.use(node)

    def selected(self, name, arguments, scopes):
        """The functions ``name`` that device code can mean, with ``arguments`` in a call."""
        found = self.functions.get(name, ())
        if len(found) < 2:
            return found
        count = None if arguments is None else len(arguments)
        if (name, count) not in self.able:
            self.able[name, count] = self.callable(found, count)
        able, by_form = self.able[name, count]
        return able if by_form is None else self.meant(name, by_form, arguments, scopes)

    def callable(self, found, count):
        """Those of the functions ``found`` that device code can call with ``count`` arguments, or name for ``None``.

        They come with a table of them by the types that they take, or ``None`` when the arguments decide nothing.
        """
        if count is not None:
            found = [
                node
                for node in found
                if count <= len(node.params or [])
                and all(_parameter(item)[2] is not None for item in node.params[count:])
            ] or found
        # Device code calls no host function, so an overload for the device is the one that it means.
        device = [node for node in found if self.is_on_device(node)]
        taken = {self.signature(node) for node in device}
        constant = [
            node
            for node in found
            if _CONSTANT_QUALIFIERS & _qualifiers(node)
            and "__host__" not in _qualifiers(node)
            and self.signature(node) not in taken
        ]
        able = [*device, *constant] or found
        # Each function for the device is in use anyway.
        if count is None or not constant or len(able) < 2:
            return able, None
        by_form = {None: []}
        for node in able:
            wanted = self.parameters(node)
            form = tuple(map(self.ranks.form, wanted[:count]))
            for key in (None, form):
                by_form.setdefault(key, []).append((node, wanted))
        return able, by_form

    def argument_type(self, node, scopes):
        found, _category = self.deduced.value(node, self.function)
        if found is None:
            found = self.spelled(self.types.type_of(node, self.function), scopes)
            if found is not None and (found.pointers or found.extents):
                # The qualifiers of what it points to are not known.
                return None
        return found

    def meant(self, name, by_form, arguments, scopes):
        """Those of the functions in ``by_form`` that a call with ``arguments`` can mean."""
        self.current = scopes
        given = [self.argument_type(item, scopes) for item in arguments]
        nodes = [
            argument_kind(item, self.is_variable, self.is_enumerator)
            for item in arguments
        ]
        key = name, tuple(map(str, given)), tuple(nodes)
        if key not in self.chosen:
            alike = by_form.get(tuple(map(self.ranks.form, given)), ())
            self.chosen[key] = self.ranks.exact(
                alike, given, nodes
            ) or self.ranks.possible(by_form[None], given, nodes)
        return self.chosen[key]

    def parameters(self, function):
        """The types of the parameters of ``function``."""
        if id(function) not in self.wanted:
            scopes = [self.members_of(getattr(function, "member_of", None))]
            self.wanted[id(function)] = [
                self.spelled(_parameter(item)[1], scopes)
                for item in function.params or []
            ]
        return self.wanted[id(function)]


def used_on_device(program, types):
    """The functions, structures and variables that the device code of ``program`` has or uses, by the id of the node.

    ``types`` is a ``TypeReader`` of ``program``.
    """
    return _Uses(program, types).run()
