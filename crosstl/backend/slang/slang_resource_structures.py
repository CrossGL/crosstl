"""Slang structures that hold resources, in a ``ParameterBlock<S>`` or a module parameter of the type ``S``.

``ParameterBlock<Material> gM;`` with a texture, a sampler and numbers in ``Material`` is one descriptor set for
slangc: the numbers form a constant buffer at binding 0 and each resource takes the next binding (Slang User's Guide,
"Parameter Blocks"). CrossGL structures hold data alone. :func:`split_resource_structures` therefore declares each
resource by itself (``gM_albedo``), leaves the numbers in ``ConstantBuffer<Material> gM``, and follows the block
through the module: ``gM.albedo`` is ``gM_albedo``, a function that takes a ``Material`` gets a copy for each block it
is called with, and a method of ``Material`` that reads a resource becomes such a function.
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import (
    ObjectProblem,
    is_static,
    node_name,
    nodes_below,
    reference,
)
from .slang_object_structures import StructureImport
from .slang_parameter_bindings import (
    VULKAN_SLOT_ATTRIBUTE,
    holds_binding,
    resource_slots,
)
from .slang_type_names import split_generic, strip_array
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    MethodCallNode,
    StructNode,
    VariableNode,
)

__all__ = ["split_resource_structures"]

_DROPPED = object()


def split_resource_structures(ast) -> None:
    """Rewrite the structures of ``ast`` that hold resources in place."""
    split = _Split(ast)
    if split.roots or split.entry_roots:
        split.run()


class _Path:
    """A part of a block: its place in the names of the resources, its type and the expression for its numbers."""

    def __init__(self, name, struct, numbers=None):
        self.name, self.struct = name, struct
        self.numbers = numbers or reference(name)


def is_entry(function) -> bool:
    return bool(getattr(function, "qualifier", None)) or any(
        str(attribute.get("name", "")).lower() in ("shader", "numthreads")
        for attribute in getattr(function, "attributes", None) or []
        if isinstance(attribute, dict)
    )


def _is_array(variable):
    return bool(getattr(variable, "array_sizes", None)) or "[" in str(variable.vtype)


class _Split:
    def __init__(self, ast):
        self.ast = ast
        self.aliases = {
            str(item.new_type if item.new_type != item.name else item.name): str(
                item.original_type
            )
            for item in getattr(ast, "typedefs", None) or []
        }
        self.structs = {
            struct.name: struct
            for struct in ast.structs
            if not getattr(struct, "generic_parameters", None)
        }
        self.holding = {}
        self.roots = {}
        self.entry_roots = {}
        self.resources = {}
        self.names = {
            str(node.name)
            for node in nodes_below(
                [ast.structs, ast.global_vars, ast.cbuffers, ast.functions]
            )
            if isinstance(getattr(node, "name", None), str)
        }
        self.lift_entry_parameters()
        for variable in ast.global_vars:
            if not isinstance(variable, VariableNode) or {
                "static",
                "groupshared",
            } & set(variable.qualifiers or []):
                continue
            struct = self.struct_of(variable.vtype)
            if struct is not None and (
                self.is_block(variable.vtype) or self.holds_resources(struct)
            ):
                self.roots[variable.name] = _Path(variable.name, struct)

    def lift_entry_parameters(self):
        """Make the blocks an entry point takes module parameters, which slangc binds after the others."""
        entries = [item for item in self.ast.functions if is_entry(item)]
        if len(entries) != 1:
            return
        for parameter in list(entries[0].params):
            if not self.takes_resources(parameter):
                continue
            if any(
                getattr(item, "name", None) == parameter.name
                for item in self.ast.global_vars
            ) or sum(
                node is not parameter
                and node_name(node) == parameter.name
                and bool(node.vtype)
                for node in nodes_below(self.ast.functions)
            ):
                raise ObjectProblem(
                    f"the entry-point parameter '{parameter.name}', whose name another declaration has"
                )
            struct = self.struct_of(parameter.vtype)
            if self.is_block(parameter.vtype) or not self.holds_data(struct):
                entries[0].params.remove(parameter)
                self.ast.global_vars.append(parameter)
                continue
            # The numbers stay a ``uniform`` parameter, which slangc passes in push constants.
            held = []
            self.declare_members(parameter.name, struct, held, [])
            self.ast.global_vars.extend(held)
            self.entry_roots[parameter.name] = _Path(parameter.name, struct)

    # ------------------------------------------------------------ types

    def plain(self, kind):
        kind = str(kind or "").strip()
        for _ in range(16):
            if kind not in self.aliases:
                break
            kind = self.aliases[kind]
        return kind

    def is_block(self, kind):
        return self.plain(kind).startswith("ParameterBlock<")

    def struct_of(self, kind):
        """The structure ``kind`` names, itself or in a ``ParameterBlock`` or ``ConstantBuffer``."""
        kind = self.plain(strip_array(str(kind or "")))
        base, arguments = split_generic(kind)
        if base in ("ParameterBlock", "ConstantBuffer") and arguments:
            kind = self.plain(arguments[0])
        return self.structs.get(kind)

    def has_own_buffer(self, kind):
        """Whether the numbers of a member of the type ``kind`` lie in a constant buffer of their own."""
        return "<" in self.plain(kind)

    def slots(self, kind):
        """:func:`resource_slots`, with a constant buffer that holds resources counted as a structure."""
        kind = self.plain(kind)
        if self.is_split_buffer(kind):
            return 0
        return resource_slots(kind)

    def is_split_buffer(self, kind):
        struct = self.struct_of(kind)
        return (
            self.plain(kind).startswith("ConstantBuffer<")
            and struct is not None
            and self.holds_resources(struct)
        )

    def fields(self, struct):
        return [
            member
            for member in struct.members
            if not is_static(member) and not getattr(member, "is_property", False)
        ]

    def holds_resources(self, struct):
        """Whether ``struct`` holds a resource, in a structure of its own too."""
        if struct.name not in self.holding:
            self.holding[struct.name] = False
            self.holding[struct.name] = any(
                self.slots(member.vtype) or self.member_struct_holds(member)
                for member in self.fields(struct)
            )
        return self.holding[struct.name]

    def member_struct_holds(self, member):
        inner = self.struct_of(member.vtype)
        return inner is not None and (
            self.is_block(member.vtype) or self.holds_resources(inner)
        )

    def holds_data(self, struct):
        return any(
            (
                not self.has_own_buffer(member.vtype)
                and self.holds_data(self.struct_of(member.vtype))
                if self.member_struct_holds(member)
                else not self.slots(member.vtype)
            )
            for member in self.fields(struct)
        )

    # ------------------------------------------------------------ the module

    def run(self):
        ast = self.ast
        for struct in self.structs.values():
            if self.holds_resources(struct):
                self.declare_accessors(struct)
        self.copies = {}
        self.written = []
        self.declare_roots()
        self.reading = {
            struct.name: self.reading_methods(struct)
            for struct in self.structs.values()
            if self.holds_resources(struct)
        }
        replaced = [
            function
            for function in ast.functions
            if any(
                self.takes_resources(item)
                for item in function.params
                if not (is_entry(function) and item.name in self.entry_roots)
            )
        ]
        entries = [item for item in replaced if is_entry(item)]
        if entries:
            raise ObjectProblem(
                f"the entry point '{entries[0].name}' with a parameter that holds resources"
            )
        for function in ast.functions:
            if function not in replaced:
                self.rewrite_function(
                    function, self.entry_roots if is_entry(function) else {}
                )
        for item in [*ast.structs, *(getattr(ast, "extensions", None) or [])]:
            for method in getattr(item, "methods", None) or []:
                if method.name not in self.reading.get(item.name, ()):
                    self.rewrite_function(method, {})
        ast.functions[:] = [
            *self.written,
            *(item for item in ast.functions if item not in replaced),
        ]
        for struct in self.structs.values():
            if self.holds_resources(struct):
                self.leave_data(struct)

    def takes_resources(self, parameter):
        struct = self.struct_of(parameter.vtype)
        return struct is not None and (
            self.is_block(parameter.vtype) or self.holds_resources(struct)
        )

    def declare_roots(self):
        """Declare the resources of each block by themselves, with the slots slangc gives them."""
        variables = self.ast.global_vars
        sets = self.descriptor_sets()
        for variable in list(variables):
            root = self.roots.get(getattr(variable, "name", None))
            if root is None:
                continue
            if _is_array(variable):
                raise ObjectProblem(
                    f"the array '{variable.name}' of structures that hold resources"
                )
            made, blocks = [], []
            if self.has_own_buffer(variable.vtype):
                self.declare_buffer(root, made)
            elif self.holds_data(root.struct):
                variable.qualifiers = list(
                    dict.fromkeys(["uniform", *(variable.qualifiers or [])])
                )
                made.append(variable)
            self.declare_members(root.name, root.struct, made, blocks)
            if self.is_block(variable.vtype):
                self.place(made, sets.get(variable.name), sets)
            elif self.has_own_buffer(variable.vtype) and made:
                # ``[[vk::binding(2)]] ConstantBuffer<S>`` places the buffer of the numbers.
                made[0].attributes = variable.attributes
                made[0].register = getattr(variable, "register", None)
            for held in blocks:
                self.place(held, None, sets)
                made += held
            index = variables.index(variable)
            variables[index : index + 1] = made
            for other in self.ast.cbuffers:
                if (getattr(other, "preceding_variables", None) or 0) > index:
                    other.preceding_variables += len(made) - 1

    def declare_buffer(self, path, made):
        if self.holds_data(path.struct):
            made.append(VariableNode(f"ConstantBuffer<{path.struct.name}>", path.name))

    def place(self, made, space, sets):
        """Give the parts of a parameter block the bindings of a descriptor set of their own."""
        if space is None:
            space = sets["free"]
            while space in sets["taken"]:
                space += 1
            sets["taken"].add(space)
        for binding, item in zip(self.bindings(made), made):
            item.register = None
            item.attributes = [
                {"name": VULKAN_SLOT_ATTRIBUTE, "arguments": [str(binding), str(space)]}
            ]

    def bindings(self, made):
        binding = 0
        for item in made:
            yield binding
            binding += resource_slots(self.plain(item.vtype))

    def descriptor_sets(self):
        """The descriptor set of each parameter block: set 0 is left to the parameters outside of blocks."""
        blocks = [
            item
            for item in self.ast.global_vars
            if isinstance(item, VariableNode) and self.is_block(item.vtype)
        ]
        loose = bool(self.ast.cbuffers) or any(
            item not in blocks and holds_binding(item) for item in self.ast.global_vars
        )
        found = {}
        for item in blocks:
            chosen = [
                attribute.get("arguments") or []
                for attribute in getattr(item, "attributes", None) or []
                if str(attribute.get("name", "")).lower() == "vk::binding"
            ]
            space = re.search(r"\bspace(\d+)", str(getattr(item, "register", "") or ""))
            if chosen and len(chosen[0]) == 2 and str(chosen[0][1]).isdigit():
                found[item.name] = int(str(chosen[0][1]))
            elif space:
                found[item.name] = int(space[1])
        return {**found, "free": int(loose), "taken": set(found.values())}

    def declare_members(self, prefix, struct, made, blocks):
        for member in self.fields(struct):
            name = f"{prefix}_{member.name}"
            if self.slots(member.vtype):
                while name in self.names:
                    name += "_"
                self.names.add(name)
                self.resources[prefix, member.name] = name
                variable = copy.deepcopy(member)
                variable.name = name
                variable.qualifiers = []
                variable.semantic = None
                made.append(variable)
            elif self.member_struct_holds(member):
                if _is_array(member):
                    raise ObjectProblem(
                        f"the array '{struct.name}.{member.name}' of structures that hold resources"
                    )
                inner = _Path(name, self.struct_of(member.vtype))
                into = made
                if self.is_block(member.vtype):
                    into = []
                    blocks.append(into)
                if self.has_own_buffer(member.vtype):
                    self.declare_buffer(inner, into)
                self.declare_members(name, inner.struct, into, blocks)

    def leave_data(self, struct):
        struct.members = [
            member
            for member in struct.members
            if is_static(member)
            or getattr(member, "is_property", False)
            or not self.slots(member.vtype)
            and (
                not self.member_struct_holds(member)
                or not self.has_own_buffer(member.vtype)
                and self.holds_data(self.struct_of(member.vtype))
            )
        ]
        struct.methods = [
            method
            for method in struct.methods
            if method.name not in self.reading[struct.name]
        ]

    def declare_accessors(self, struct):
        """Methods for the properties and subscripts of ``struct``, whose code may read a resource."""
        members = {item.name for item in [*struct.members, *struct.methods]}
        struct.resource_accessors = accessors = {}
        for member in list(struct.members):
            if getattr(member, "is_property", False):
                struct.members.remove(member)
                accessors[member.name] = StructureImport.accessor_pair(
                    self, struct, member.name, member.vtype, [], member, members
                )
        for method in list(struct.methods):
            if getattr(method, "is_subscript", False):
                count = len(method.params)
                struct.methods.remove(method)
                accessors["[]", count] = StructureImport.accessor_pair(
                    self,
                    struct,
                    f"at{count}" if count > 1 else "at",
                    method.return_type,
                    method.params,
                    method,
                    members,
                )

    def accessor(self, node):
        """``(path, accessor, indices)`` where ``node`` names a property or subscript of a part of a block."""
        if isinstance(node, ArrayAccessNode):
            path = self.path(node.array)
            indices = getattr(node.index, "expressions", None) or [node.index]
            key = "[]", len(indices)
        elif isinstance(node, MemberAccessNode):
            path, indices, key = self.path(node.object), [], node.member
        else:
            return None
        found = (
            getattr(path.struct, "resource_accessors", {}).get(key) if path else None
        )
        return (path, found, list(indices)) if found else None

    def read_accessor(self, path, accessor, indices):
        if "get" not in accessor:
            raise ObjectProblem("a read of a property or subscript without a getter")
        return self.method_of(path, accessor["get"], copy.deepcopy(indices))

    def write_accessor(self, node):
        path, accessor, indices = self.accessor(node.left)
        if "set" not in accessor:
            raise ObjectProblem("a write to a property or subscript without a setter")
        value = node.right
        if node.operator != "=":
            value = BinaryOpNode(
                (
                    MethodCallNode(
                        node.left.array, accessor["get"], copy.deepcopy(indices)
                    )
                    if isinstance(node.left, ArrayAccessNode)
                    else copy.deepcopy(node.left)
                ),
                node.operator[:-1],
                value,
            )
        return self.method_of(path, accessor["set"], [*indices, value])

    def reading_methods(self, struct):
        """The methods of ``struct`` that use a resource it holds, by a call of another method too."""
        held = {
            member.name
            for member in self.fields(struct)
            if self.slots(member.vtype) or self.member_struct_holds(member)
        }
        found = set()
        while True:
            more = {
                method.name
                for method in struct.methods
                if any(
                    getattr(node, field, None) in held | found
                    for node in nodes_below(method.body)
                    for field in ("name", "member", "method")
                    if isinstance(getattr(node, field, None), str)
                )
            }
            if more <= found:
                return found
            found |= more

    # ------------------------------------------------------------ functions

    def rewrite_function(self, function, bound, receiver=None):
        """Rewrite a body in which the parameters in ``bound`` and ``this`` stand for parts of the blocks."""
        declared = {item.name for item in function.params} | {
            node.name
            for node in nodes_below(function.body)
            if isinstance(node, VariableNode) and node.vtype
        }
        self.scope = {
            **{name: root for name, root in self.roots.items() if name not in declared},
            **bound,
        }
        self.receiver = receiver
        self.declared = declared
        self.followed = set(bound)
        if isinstance(function.body, list):
            function.body[:] = self.items(function.body)
        elif function.body is not None:
            function.body = self.node(function.body)
        for node in nodes_below(function.body):
            # A method reads the numbers of the block, not those of a copy the function changed.
            if (
                isinstance(node, AssignmentNode)
                and self.root(node.left) in self.followed
            ):
                raise ObjectProblem(
                    f"a write to '{self.root(node.left)}', a copy of a structure that holds resources"
                )

    def root(self, node):
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            node = node.object if isinstance(node, MemberAccessNode) else node.array
        plain = isinstance(node, VariableNode) and not node.vtype
        return node.name if plain else None

    def items(self, values):
        made = [self.node(item) for item in values]
        return [item for item in made if item is not _DROPPED]

    def path(self, node):
        """The part of a block ``node`` names, as a :class:`_Path`, or ``None``."""
        if isinstance(node, VariableNode) and not node.vtype:
            if node.name == "this" and self.receiver is not None:
                return self.receiver
            if node.name in self.scope:
                return self.scope[node.name]
            if self.receiver is not None and node.name not in self.declared:
                return self.part(self.receiver, node.name)
            return None
        if isinstance(node, MemberAccessNode):
            outer = self.path(node.object)
            return self.part(outer, node.member) if outer is not None else None
        return None

    def part(self, path, name):
        for member in self.fields(path.struct):
            if member.name == name and self.member_struct_holds(member):
                return _Path(
                    f"{path.name}_{name}",
                    self.struct_of(member.vtype),
                    (
                        None
                        if self.has_own_buffer(member.vtype)
                        else MemberAccessNode(copy.deepcopy(path.numbers), name)
                    ),
                )
        return None

    def resource(self, node):
        """The variable that holds the resource ``node`` names, or ``None``."""
        if isinstance(node, MemberAccessNode):
            outer, name = self.path(node.object), node.member
        elif (
            isinstance(node, VariableNode)
            and not node.vtype
            and self.receiver is not None
            and node.name not in self.declared
        ):
            outer, name = self.receiver, node.name
        else:
            return None
        return self.resources.get((outer.name, name)) if outer is not None else None

    def node(self, node):
        if isinstance(node, list):
            return self.items(node)
        if not isinstance(node, ASTNode) or isinstance(
            node, (StructNode, FunctionNode)
        ):
            return node
        found = self.resource(node)
        if found is not None:
            return reference(found)
        if isinstance(node, MemberAccessNode) or (
            isinstance(node, VariableNode)
            and node.name != "this"
            and node.name not in self.scope
        ):
            path = self.path(node)
            if path is not None and isinstance(path.numbers, VariableNode):
                # The numbers of ``g.sub`` lie in a constant buffer of their own.
                return copy.deepcopy(path.numbers)
        if isinstance(node, AssignmentNode):
            if self.accessor(node.left) is not None:
                return self.write_accessor(node)
            if self.alias(node):
                return _DROPPED
        found = self.accessor(node)
        if found is not None:
            return self.read_accessor(*found)
        if isinstance(node, FunctionCallNode):
            if self.receiver is not None and any(
                method.name == node.name for method in self.receiver.struct.methods
            ):
                # A method calls another one of its structure.
                return self.node(
                    MethodCallNode(reference("this"), node.name, node.args)
                )
            self.call(node)
        elif isinstance(node, MethodCallNode):
            made = self.method_call(node)
            if made is not None:
                return made
        elif self.receiver is not None and isinstance(node, VariableNode):
            made = self.receiver_data(node)
            if made is not None:
                return made
        for field, value in list(vars(node).items()):
            if isinstance(value, (ASTNode, list)):
                made = self.node(value)
                setattr(node, field, [] if made is _DROPPED else made)
        return node

    def receiver_data(self, node):
        """A number of the structure whose method this is, read from the block: ``scale`` is ``gM.scale``."""
        if node.vtype:
            return None
        if node.name == "this":
            return copy.deepcopy(self.receiver.numbers)
        if node.name in self.declared or not any(
            member.name == node.name for member in self.fields(self.receiver.struct)
        ):
            return None
        return MemberAccessNode(copy.deepcopy(self.receiver.numbers), node.name)

    def alias(self, node):
        """Follow ``Material m = gM;``: ``m`` names the block from here on."""
        left = node.left
        if not isinstance(left, VariableNode) or not left.vtype:
            return False
        struct = self.struct_of(left.vtype)
        source = self.path(node.right)
        if struct is None or source is None or not self.takes_resources(left):
            return False
        self.scope[left.name] = source
        self.followed.add(left.name)
        return not self.holds_data(struct)

    def call(self, node):
        paths = {
            index: path
            for index, path in enumerate(map(self.path, node.args))
            if path is not None
            and (self.holds_resources(path.struct) or self.takes_block(node, index))
        }
        if not paths or not isinstance(node.name, str):
            return
        candidates = [
            function
            for function in self.ast.functions
            if function.name == node.name
            and len(function.params) >= len(node.args)
            and all(
                self.takes_resources(function.params[index])
                and self.struct_of(function.params[index].vtype) is path.struct
                for index, path in paths.items()
            )
        ]
        if len(candidates) != 1:
            if any(self.holds_resources(path.struct) for path in paths.values()):
                raise ObjectProblem(
                    f"the call of '{node.name}' with a structure that holds resources"
                )
            return
        function = candidates[0]
        node.name = self.copy_for(function, paths, None)
        node.args = [
            value
            for index, value in enumerate(node.args)
            if index not in paths or self.holds_data(paths[index].struct)
        ]

    def takes_block(self, node, index):
        """Whether the parameter ``index`` of the function ``node`` calls is itself a ``ParameterBlock``."""
        return any(
            function.name == node.name
            and len(function.params) > index
            and self.is_block(function.params[index].vtype)
            for function in self.ast.functions
        )

    def method_call(self, node):
        path = self.path(node.object)
        if path is None or node.method not in self.reading.get(path.struct.name, ()):
            return None
        return self.method_of(path, node.method, node.args)

    def method_of(self, path, name, arguments):
        methods = [
            method
            for method in path.struct.methods
            if method.name == name and len(method.params) >= len(arguments)
        ]
        if len(methods) != 1:
            raise ObjectProblem(f"the call of the overloaded method '{name}'")
        made = FunctionCallNode(name, self.items(arguments))
        made.name = self.copy_for(methods[0], {}, path)
        return made

    def copy_for(self, function, paths, receiver):
        """The name of the copy of ``function`` for these parts of the blocks."""
        key = (
            id(function),
            tuple((index, path.name) for index, path in paths.items()),
            receiver.name if receiver is not None else None,
        )
        if key in self.copies:
            return self.copies[key]
        parts = [path.name for path in paths.values()]
        name = "_".join([*([receiver.name] if receiver else []), function.name, *parts])
        while name in self.names:
            name += "_"
        self.names.add(name)
        self.copies[key] = name
        made = copy.deepcopy(function)
        made.name = name
        made.qualifiers = [
            item for item in made.qualifiers or [] if item not in ("static", "override")
        ]
        if receiver is not None:
            made.attributes = []
        bound = {made.params[index].name: path for index, path in paths.items()}
        for index in paths:
            made.params[index].vtype = paths[index].struct.name
        made.params = [
            item
            for index, item in enumerate(made.params)
            if index not in paths or self.holds_data(paths[index].struct)
        ]
        saved = self.scope, self.receiver, self.declared, self.followed
        # A bound parameter's numbers are still read from the parameter.
        self.rewrite_function(made, bound, receiver)
        self.scope, self.receiver, self.declared, self.followed = saved
        self.written.append(made)
        return name
