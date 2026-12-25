"""Inherited and static members of HLSL structs.

CrossGL structures have neither base structures nor static members, so :func:`lower_struct_members` rewrites the
HLSL program before it is emitted:

* A struct starts with the fields of its base, the order in which DXC lays them out. It also takes the base's member
  functions. A function that the struct overrides stays callable as ``Base::f()``, and a base function that calls it
  still runs the base's one, because HLSL has no virtual functions.
* ``static const int N = 3;`` in a struct becomes the file-scope constant ``Owner::N``, the name that an out-of-line
  definition already has. An array size inside the struct takes the constant's value.
* A member operator (``C operator*(C other)``) gets a name that a CrossGL function can have.

A base that the program does not declare is an interface, which holds only prototypes. Struct templates keep their
members as written.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import (
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    StructNode,
    VariableNode,
)
from .struct_methods import walk

__all__ = [
    "is_static_member",
    "lower_struct_members",
    "operator_function_name",
]

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
_OPERATOR_NAMES = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "modulo",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shift_left",
    ">>": "shift_right",
    "<": "less",
    ">": "greater",
    "<=": "less_equal",
    ">=": "greater_equal",
    "==": "equal",
    "!=": "not_equal",
    "&&": "logical_and",
    "||": "logical_or",
    "[]": "subscript",
    "()": "call",
}


def operator_function_name(operator):
    """The member function name of the overloaded ``operator``, or ``None`` when HLSL cannot overload it."""
    name = _OPERATOR_NAMES.get(str(operator).strip())
    return None if name is None else f"operator_{name}"


def is_static_member(member):
    return isinstance(member, VariableNode) and any(
        str(qualifier).lower() == "static"
        for qualifier in getattr(member, "qualifiers", None) or []
    )


class _StructMembers:
    def __init__(self, ast, children, refuse):
        self.ast = ast
        self.children = children
        self.refuse = refuse
        self.structs = {
            struct.name: struct
            for struct in getattr(ast, "structs", None) or []
            if isinstance(struct, StructNode)
            and isinstance(getattr(struct, "name", None), str)
            and not getattr(struct, "is_forward_declaration", False)
            and getattr(struct, "template_parameters", None) is None
        }
        # For each struct, the name its copy of an ancestor's member function has.
        self.inherited = {}
        self.lowered = set()

    def functions_of(self, struct):
        """The bodies written for ``struct``: its inline member functions and its out-of-line definitions."""
        prefix = f"{struct.name}::"
        inline = [
            method
            for method in getattr(struct, "methods", None) or []
            if isinstance(method, FunctionNode)
        ]
        return inline + [
            function
            for function in getattr(self.ast, "functions", None) or []
            if isinstance(getattr(function, "name", None), str)
            and function.name.startswith(prefix)
        ]

    def definitions(self, struct):
        """``struct``'s member functions with their bodies, each named as in the struct."""
        found = []
        out_of_line = {}
        for function in self.functions_of(struct):
            if "::" in str(function.name):
                name = function.name.rsplit("::", 1)[1]
                out_of_line.setdefault((name, _signature(function)), function)
        for method in getattr(struct, "methods", None) or []:
            if not isinstance(method, FunctionNode) or not isinstance(method.name, str):
                continue
            definition = method
            if getattr(method, "is_prototype", False):
                definition = out_of_line.get((method.name, _signature(method)))
                if definition is None:
                    continue
            found.append((method, definition))
        return found

    def lower(self, struct):
        if struct.name in self.lowered:
            return
        self.lowered.add(struct.name)
        self._name_operators(struct)
        struct.static_members = {}
        struct.static_values = {}
        bases = [
            base
            for name in getattr(struct, "base_classes", None) or []
            for base in [self.structs.get(str(name).strip())]
            if base is not None and base is not struct
        ]
        struct.ancestors = []
        for base in bases:
            self.lower(base)
            struct.static_members.update(base.static_members)
            struct.static_values.update(base.static_values)
            struct.ancestors.extend([base.name, *base.ancestors])
        own = {name: name for name in self._method_names(struct)}
        self.inherited[struct.name] = {
            (struct.name, name): current for name, current in own.items()
        }
        self._move_static_members(struct)
        for base in bases:
            self._inherit(struct, base, set(own))

    @staticmethod
    def _method_names(struct):
        return [
            method.name
            for method in getattr(struct, "methods", None) or []
            if isinstance(method, FunctionNode) and isinstance(method.name, str)
        ]

    def _name_operators(self, struct):
        for function in self.functions_of(struct):
            owner, separator, name = str(function.name).rpartition("::")
            if name.startswith("operator"):
                renamed = operator_function_name(name[len("operator") :])
                if renamed is not None:
                    function.name = f"{owner}{separator}{renamed}"

    def _move_static_members(self, struct):
        kept = []
        for member in struct.members or []:
            if not is_static_member(member):
                kept.append(member)
                continue
            qualified = f"{struct.name}::{member.name}"
            struct.static_members[member.name] = (qualified, member.vtype)
            if member.value is None:
                # Defined out of line as ``Owner::NAME``.
                continue
            struct.static_values[member.name] = member.value
            constant = copy.copy(member)
            constant.name = qualified
            constant.value = _with_static_names(
                copy.deepcopy(member.value), struct, self.children
            )
            self._declare(constant)
        struct.members = kept
        for member in kept:
            if isinstance(member, VariableNode):
                _substitute_array_sizes(member, struct.static_values)

    def _declare(self, constant):
        """Declare ``constant`` at file scope, after the last variable that its value reads."""
        variables = list(getattr(self.ast, "global_variables", None) or [])
        read = set()
        for node in [constant.value, *walk(constant.value, self.children)]:
            if isinstance(node, str):
                read.add(node)
            elif hasattr(node, "__dict__"):
                for item in vars(node).values():
                    items = item if isinstance(item, (list, tuple)) else [item]
                    read.update(i for i in items if isinstance(i, str))
        position = 0
        for index, variable in enumerate(variables):
            if getattr(variable, "name", None) in read:
                position = index + 1
        variables.insert(position, constant)
        self.ast.global_variables = variables

    def _inherit(self, struct, base, own):
        fields = {
            member.name
            for member in struct.members or []
            if isinstance(member, VariableNode)
        }
        base_fields = [
            member for member in base.members or [] if isinstance(member, VariableNode)
        ]
        hidden = sorted(fields & {member.name for member in base_fields})
        if hidden:
            self.refuse(
                f"HLSL struct '{struct.name}' declares the member '{hidden[0]}' of its base '{base.name}' again"
            )
            return
        struct.members = [copy.deepcopy(member) for member in base_fields] + list(
            struct.members or []
        )
        renames = {
            name: f"{base.name}_{name}" if name in own else name
            for name in self._method_names(base)
        }
        origins = self.inherited[struct.name]
        for origin, current in self.inherited[base.name].items():
            origins[origin] = _renamed(current, renames)
        for name, current in renames.items():
            origins[(base.name, name)] = current
        methods = list(getattr(struct, "methods", None) or [])
        written = self.functions_of(struct)
        for method, definition in self.definitions(base):
            inherited = copy.deepcopy(definition)
            inherited.name = renames[method.name]
            inherited.is_prototype = False
            inherited.qualifiers = list(getattr(method, "qualifiers", None) or [])
            self._rename_calls(inherited, renames, {})
            methods.append(inherited)
        struct.methods = methods
        qualified = {
            f"{owner}::{name}": current for (owner, name), current in origins.items()
        }
        for function in written:
            self._rename_calls(function, {}, qualified)

    def _rename_calls(self, function, renames, qualified):
        for node in walk(getattr(function, "body", None), self.children):
            if not isinstance(node, FunctionCallNode):
                continue
            if isinstance(node.name, str):
                node.name = _renamed(node.name, renames | qualified)
            elif isinstance(node.name, MemberAccessNode) and node.name.object == "this":
                member = node.name.member
                if isinstance(member, str):
                    node.name.member = _renamed(member, renames)


def _renamed(name, renames):
    """``name`` after ``renames``; the names it does not list stay as they are."""
    return renames[name] if name in renames else name


def _signature(function):
    return tuple(
        str(getattr(parameter, "vtype", None))
        for parameter in getattr(function, "params", None) or []
    )


def _with_static_names(value, struct, children):
    """``value`` with the struct's own constants spelled ``Owner::NAME``."""
    names = {
        name: qualified for name, (qualified, _type) in struct.static_members.items()
    }
    if isinstance(value, str):
        return _renamed(value, names)
    for node in walk(value, children):
        for field, item in list(vars(node).items()):
            if field in {"name", "member", "op", "operator"}:
                continue
            if isinstance(item, str) and item in names:
                setattr(node, field, names[item])
            elif isinstance(item, list):
                setattr(
                    node,
                    field,
                    [_renamed(i, names) if isinstance(i, str) else i for i in item],
                )
    return value


def _substitute_array_sizes(member, values):
    sizes = getattr(member, "array_sizes", None)
    if not sizes or not values:
        return
    member.array_sizes = [_substituted(size, values) for size in sizes]


def _substituted(size, values, depth=0):
    """The array size with static constants replaced by their values."""
    if depth > 16:
        return size
    if isinstance(size, str):
        name = size.strip()
        if _IDENTIFIER.fullmatch(name) and name in values:
            return _substituted(copy.deepcopy(values[name]), values, depth + 1)
        return size
    if hasattr(size, "__dict__"):
        for field, item in list(vars(size).items()):
            if field not in {"name", "member", "op", "operator"}:
                if isinstance(item, str) or hasattr(item, "__dict__"):
                    setattr(size, field, _substituted(item, values, depth + 1))
    return size


def lower_struct_members(ast, children, refuse):
    """Give every struct of ``ast`` its inherited members and move its static ones to file scope, in place."""
    members = _StructMembers(ast, children, refuse)
    for struct in list(members.structs.values()):
        members.lower(struct)
