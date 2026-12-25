"""The constructors, properties, subscripts and static members of Slang structures, as functions and variables."""

from __future__ import annotations

import copy

from .slang_object_nodes import (
    ObjectProblem,
    is_static,
    plain_function,
    reference,
)
from .slang_type_names import (
    array_element,
)
from .SlangAst import (
    AssignmentNode,
    ASTNode,
    MethodCallNode,
    ReturnNode,
    VariableNode,
)

__all__ = ["StructureImport"]


class StructureImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ structures

    def write_struct(self, struct):
        if id(struct) in self.lowered:
            return
        self.lowered.add(id(struct))
        self.lower_members(struct)
        self.declare_statics(struct)
        self.written_structs.append(struct)
        self.pending.append((self.lower_struct_methods, struct))
        if not getattr(struct, "is_forward_declaration", False):
            self.declare_constructors(struct)

    def lower_members(self, struct):
        for member in struct.members:
            member.vtype = self.lower_type(member.vtype)
        for nested in getattr(struct, "structs", None) or []:
            self.lower_members(nested)

    def declare_statics(self, struct):
        """A module variable ``S_count`` for each ``static`` member ``count`` of ``S``."""
        struct.statics = {}
        for member in struct.members:
            if not is_static(member) or getattr(member, "is_property", False):
                continue
            name = self.unique(f"{struct.name}_{member.name}")
            struct.statics[member.name] = name
            variable = copy.deepcopy(member)
            variable.name = name
            variable.value = None
            self.scopes[0][name] = self.member_type(member)
            self.pending.append((self.write_static, (struct, member, variable)))

    def write_static(self, work):
        struct, member, variable = work
        previous, self.receiver = self.receiver, struct
        self.lower_sizes(variable)
        item = variable
        if member.value is not None:
            value = self.expression(member.value, self.member_type(member))
            item = AssignmentNode(variable, value)
        self.receiver = previous
        self.statics.append(item)

    def lower_sizes(self, variable):
        sizes = getattr(variable, "array_sizes", None)
        if sizes:
            variable.array_sizes = [
                self.expression(size) if isinstance(size, ASTNode) else size
                for size in sizes
            ]

    def static_name(self, struct, name):
        if struct is None:
            return None
        for owner in (struct, *(base for _, base in self.bases(struct))):
            if name in getattr(owner, "statics", {}):
                return owner.statics[name]
        return None

    def fields(self, struct):
        return [
            member
            for member in struct.members
            if not is_static(member) and not getattr(member, "is_property", False)
        ]

    def constructors(self, struct):
        return [
            method
            for method in getattr(struct, "methods", None) or []
            if method.name == "__init" and not getattr(method, "is_declaration", False)
        ]

    def constructor_name(self, struct):
        name = getattr(struct, "constructor_name", None)
        if name is None:
            name = struct.constructor_name = self.unique(f"{struct.name}_init")
        return name

    def needs_construction(self, type_name, seen=()):
        """Whether an empty value of the type is more than zeros."""
        element = array_element(type_name)
        if element is not None:
            return self.needs_construction(element, seen)
        struct = self.struct_of(type_name)
        if struct is None or struct.name in seen:
            return False
        if getattr(struct, "constructor_name", None) or self.constructors(struct):
            return True
        return any(
            member.value is not None
            or self.needs_construction(self.member_type(member), (*seen, struct.name))
            for member in self.fields(struct)
        )

    def declare_constructors(self, struct):
        """``S S_init(...)`` and the member function with its body, for each ``__init``."""
        for index, constructor in enumerate(self.constructors(struct)):
            name = self.constructor_name(struct)
            body_name = self.unique(f"{struct.name}_construct_{index}")
            parameters = copy.deepcopy(constructor.params)
            for parameter in constructor.params:
                parameter.value = None
            constructor.name = body_name
            constructor.return_type = "void"
            constructor.attributes = [{"name": "mutating", "arguments": []}]
            free = plain_function(struct.name, name, parameters, [])
            made = "constructed_"
            free.body = [
                AssignmentNode(
                    VariableNode(struct.name, made), self.default_struct(struct)
                ),
                MethodCallNode(
                    reference(made),
                    body_name,
                    [reference(parameter.name) for parameter in parameters],
                ),
                ReturnNode(reference(made)),
            ]
            if getattr(constructor, "generic_parameters", None):
                free.generic_parameters = constructor.generic_parameters
                free.generic_constraints = copy.deepcopy(
                    getattr(constructor, "generic_constraints", None) or []
                )
                free.needs_copies = True
                free.body[0].right.is_finished = True
                self.generic_functions.setdefault(name, []).append(free)
                continue
            self.functions.setdefault(name, []).append(free)
            self.written_functions.append(free)
            self.pending.append((self.lower_function, free))

    def lower_struct_methods(self, struct):
        if not hasattr(struct, "methods"):
            return
        for nested in getattr(struct, "structs", None) or []:
            self.lower_struct_methods(nested)
        self.receiver = struct
        self.declare_accessors(struct)
        for method in list(struct.methods):
            if getattr(method, "generic_parameters", None):
                continue
            self.lower_method(struct, method)
        for member in struct.members:
            self.lower_sizes(member)
        self.receiver = None

    def lower_method(self, struct, method):
        previous, self.receiver = self.receiver, struct
        self.lower_function(method)
        self.receiver = previous

    def declare_accessors(self, struct):
        """Member functions for the accessors of the properties and subscripts of ``struct``."""
        if getattr(struct, "accessors", None) is not None:
            return struct.accessors
        struct.accessors = {}
        subscripts = [
            method
            for method in struct.methods
            if getattr(method, "is_subscript", False)
        ]
        members = {member.name for member in struct.members} | {
            method.name for method in struct.methods
        }
        for member in struct.members:
            if getattr(member, "is_property", False):
                struct.accessors[member.name] = self.accessor_pair(
                    struct, member.name, self.member_type(member), [], member, members
                )
        for method in subscripts:
            key = "[]", len(method.params)
            if key in struct.accessors:
                raise ObjectProblem(
                    f"two subscripts of '{struct.name}' with as many indices"
                )
            struct.accessors[key] = self.accessor_pair(
                struct,
                f"at{len(method.params)}" if len(method.params) > 1 else "at",
                method.return_type,
                method.params,
                method,
                members,
            )
        struct.methods = [item for item in struct.methods if item not in subscripts]
        return struct.accessors

    def accessor_pair(self, struct, name, value_type, parameters, node, members):
        accessors = dict(node.property_accessors or {})
        location = accessors.pop("ref", None)
        if location is not None:
            if len(location) != 1 or not isinstance(location[0], ReturnNode):
                raise ObjectProblem(
                    f"the 'ref' accessor of '{struct.name}.{name}', which does more than return a location"
                )
            accessors.setdefault("get", location)
            accessors["set"] = [
                AssignmentNode(copy.deepcopy(location[0].value), reference("newValue"))
            ]
        generic = getattr(node, "generic_parameters", None)
        made = {"type": value_type, "generic": struct if generic else None}
        incoming = getattr(node, "setter_parameter", None) or "newValue"
        for kind, body in accessors.items():
            if kind not in ("get", "set"):
                raise ObjectProblem(f"the '{kind}' accessor of '{struct.name}.{name}'")
            method_name = f"{kind}_{name}"
            while method_name in members:
                method_name += "_"
            members.add(method_name)
            method = plain_function(
                value_type if kind == "get" else "void",
                method_name,
                copy.deepcopy(parameters),
                body,
                qualifiers=["static"] if is_static(node) else [],
            )
            if kind == "set":
                method.params.append(VariableNode(value_type, incoming))
                method.attributes = [{"name": "mutating", "arguments": []}]
            if generic:
                method.generic_parameters = generic
                method.generic_constraints = copy.deepcopy(
                    getattr(node, "generic_constraints", None) or []
                )
            struct.methods.append(method)
            made[kind] = method_name
        return made

    def strip_struct(self, struct):
        """Leave the fields and the plain member functions of a rewritten structure."""
        if getattr(struct, "is_forward_declaration", False):
            return
        struct.members = [
            member
            for member in struct.members
            if not getattr(member, "is_property", False)
            and member.name not in getattr(struct, "statics", {})
        ]
        for member in struct.members:
            if not is_static(member):
                member.value = None
        struct.methods = [
            method
            for method in getattr(struct, "methods", None) or []
            if not getattr(method, "generic_parameters", None)
        ]
        for nested in getattr(struct, "structs", None) or []:
            self.strip_struct(nested)
