"""Rust's ``Ray { t_max: 1.0, ..ray }``: the fields that the expression leaves out come from another structure.

CrossGL names every field of a structure expression. A base that is a place, such as ``ray`` or ``self.rays[i]``, is
read once for each field that is left out. Another base, such as ``Ray::new(origin)``, has to be computed once, so a
generated function takes it with the given fields and returns the structure. ``..Default::default()`` is the default
of the structure (Rust Reference, "Functional update syntax").
"""

from __future__ import annotations

from ..common_ast import (
    ArrayAccessNode,
    ASTNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
)
from .RustAst import DereferenceNode, ReferenceNode, StructInitializationNode

__all__ = ["lower_struct_updates"]

_DEFAULTS = frozenset({"Default::default", "core::default::Default::default"})


def lower_struct_updates(program, parse, refuse):
    """Give every structure expression of ``program`` all its fields; ``parse`` reads the generated functions."""
    updates = _Updates(program, parse, refuse)
    for block in program.impl_blocks:
        updates.own = str(block.struct_name).split("<")[0]
        updates.rewrite(block)
    updates.own = None
    for items in (program.functions, program.global_variables):
        updates.rewrite(items)
    program.functions.extend(updates.functions.values())


class _Updates:
    def __init__(self, program, parse, refuse):
        self.parse = parse
        self.refuse = refuse
        self.structs = {struct.name: struct for struct in program.structs}
        self.aliases = {
            str(alias.name): str(alias.alias_type).split("<")[0]
            for alias in getattr(program, "type_aliases", None) or []
            if getattr(alias, "alias_type", None)
        }
        self.functions = {}
        self.own = None

    def rewrite(self, value):
        """``value`` with the structure expressions below it completed."""
        if isinstance(value, list):
            value[:] = [self.rewrite(item) for item in value]
        elif isinstance(value, tuple):
            return tuple(self.rewrite(item) for item in value)
        elif isinstance(value, ASTNode):
            for field, item in list(vars(value).items()):
                if isinstance(item, (list, tuple, ASTNode)):
                    made = self.rewrite(item)
                    if made is not item:
                        setattr(value, field, made)
            if isinstance(value, StructInitializationNode):
                return self.completed(value)
        return value

    def completed(self, node):
        fields = list(node.fields)
        if not fields or fields[-1][0] != "..":
            return node
        base = fields.pop()[1]
        name = self.own if node.struct_name == "Self" else str(node.struct_name)
        name = str(name).split("<")[0].rsplit("::", 1)[-1]
        struct = self.structs.get(self.aliases.get(name, name))
        if struct is None:
            return self.refuse(
                f"the structure update of '{node.struct_name}' has no CrossGL form: the program does not declare it"
            )
        given = {field for field, _value in fields}
        missing = [member.name for member in struct.members if member.name not in given]
        if isinstance(base, FunctionCallNode) and str(base.name) in _DEFAULTS:
            base = FunctionCallNode(f"{struct.name}::default", [])
        if _is_place(base):
            while isinstance(base, (DereferenceNode, ReferenceNode)):
                base = base.expression
            fields += [(field, MemberAccessNode(base, field)) for field in missing]
            node.fields = fields
            return node
        if any(not str(generic).startswith("'") for generic in struct.generics):
            return self.refuse(
                f"a structure update of the generic '{struct.name}' with a computed base has no CrossGL form"
            )
        return FunctionCallNode(
            self.function(struct, [field for field, _value in fields]),
            [base, *(value for _field, value in fields)],
        )

    def function(self, struct, given):
        """The name of the function that takes a base and the fields ``given``."""
        name = "_".join(["cgl_update", struct.name, *given])
        if name in self.functions:
            return name
        parameters = "".join(f", given_{field}: u32" for field in given)
        values = ", ".join(
            f"{member.name}: "
            + (
                f"given_{member.name}"
                if member.name in given
                else f"base.{member.name}"
            )
            for member in struct.members
        )
        source = (
            f"fn {name}(base: {struct.name}{parameters}) -> {struct.name} "
            f"{{ {struct.name} {{ {values} }} }}"
        )
        function = self.parse(source).functions[0]
        types = {member.name: member.vtype for member in struct.members}
        for parameter, field in zip(function.params[1:], given):
            parameter.vtype = types[field]
        self.functions[name] = function
        return name


def _is_place(node):
    """Whether reading ``node`` once for each field gives the same as reading it once."""
    if isinstance(node, (DereferenceNode, ReferenceNode)):
        return _is_place(node.expression)
    if isinstance(node, MemberAccessNode):
        return _is_place(node.object)
    if isinstance(node, ArrayAccessNode):
        return _is_place(node.array) and not _calls(node.index)
    return isinstance(node, str)


def _calls(value):
    if isinstance(value, (list, tuple)):
        return any(map(_calls, value))
    if not isinstance(value, ASTNode):
        return False
    return isinstance(value, (FunctionCallNode, MethodCallNode)) or _calls(
        list(vars(value).values())
    )
