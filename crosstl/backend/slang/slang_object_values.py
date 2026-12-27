"""Values of Slang structures: initializer lists, default members and ``Optional``."""

from __future__ import annotations

import copy
import re

from .slang_atomic_type_import import (
    atomic_element,
)
from .slang_object_nodes import (
    ObjectProblem,
    node_name,
    nodes_below,
)
from .slang_type_names import (
    array_element,
    array_length,
    evaluated,
    vector_parts,
)
from .SlangAst import (
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = ["ValueImport"]

OPTIONAL = "Optional"
_MAX_ELEMENTS = 4096


class ValueImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ values

    def initialized(self, kind, elements):
        """The value of type ``kind`` that takes its parts from the front of ``elements``, which it removes."""
        element = array_element(kind)
        if element is not None:
            count = self.count(kind)
            if count is None:
                count = len(elements)
            return InitializerListNode(
                [self.part(element, elements) for _ in range(count)]
            )
        struct = self.struct_of(kind)
        if struct is None:
            return self.part(kind, elements)
        constructors = self.original_constructors(struct)
        if constructors:
            if elements or any(not item.params for item in constructors):
                arguments, elements[:] = list(elements), []
                return self.constructor_call(struct, arguments)
        return self.made(
            FunctionCallNode(
                struct.name,
                [
                    self.part(self.member_type(member), elements, member.value)
                    for member in self.fields(struct)
                ],
            )
        )

    def constructor_call(self, struct, arguments):
        constructors = [
            item
            for item in self.original_constructors(struct)
            if sum(parameter.value is None for parameter in item.params)
            <= len(arguments)
            <= len(item.params)
        ]
        if not constructors:
            raise ObjectProblem(
                f"a value of '{struct.name}' from {len(arguments)} arguments, which no constructor takes"
            )
        expected = (
            [self.member_type(item) for item in constructors[0].params]
            if len(constructors) == 1
            else [None] * len(arguments)
        )
        if constructors[0] in self.generic_functions.get(
            self.constructor_name(struct), []
        ):
            values = [self.expression(item) for item in arguments]
            made = self.copy_call(self.constructor_name(struct), values)
            return FunctionCallNode(made.name, values)
        return FunctionCallNode(
            self.constructor_name(struct),
            [self.expression(item, kind) for item, kind in zip(arguments, expected)],
        )

    def part(self, kind, elements, default=None):
        """One member or element of type ``kind``, taken from ``elements`` or given its default value."""
        if not elements:
            if default is not None:
                return self.expression(copy.deepcopy(default), kind)
            return self.default_value(kind)
        first = elements[0]
        aggregate = array_element(kind) is not None or self.struct_of(kind) is not None
        if isinstance(first, InitializerListNode):
            elements.pop(0)
            if not aggregate:
                parts = vector_parts(kind)
                if parts is not None and len(first.elements) > 1:
                    return VectorConstructorNode(
                        kind, [self.expression(item) for item in first.elements]
                    )
                if len(first.elements) > 1:
                    raise ObjectProblem(f"an initializer list for '{kind}'")
                if not first.elements:
                    return self.default_value(kind)
                return self.expression(first.elements[0], kind)
            inner = list(first.elements)
            made = self.initialized(kind, inner)
            if inner:
                raise ObjectProblem(
                    f"an initializer list with too many values for '{kind}'"
                )
            return made
        found = self.type_of(first)
        if aggregate and not self.is_optional(kind):
            if found is None:
                raise ObjectProblem(
                    f"an initializer list whose value for '{kind}' has a type that could not be found"
                )
            if self.struct_of(found) is None and array_element(found) is None:
                return self.initialized(kind, elements)
        elements.pop(0)
        return self.expression(first, kind)

    def count(self, kind):
        length = array_length(kind)
        count = evaluated(str(length), self.constant)
        if count is not None and count > _MAX_ELEMENTS:
            raise ObjectProblem(f"an array of {count} constructed elements")
        return count

    def constant(self, name):
        for item in self.ast.global_vars:
            if isinstance(item, AssignmentNode) and item.left.name == name:
                return evaluated(
                    node_name(item.right) or str(item.right), self.constant
                )
        for struct in self.structs.values():
            for member, static in getattr(struct, "statics", {}).items():
                if static == name:
                    value = next(i.value for i in struct.members if i.name == member)
                    return evaluated(node_name(value) or str(value), self.constant)
        return None

    def default_struct(self, struct):
        """The members of ``struct`` with their default values, before a constructor runs."""
        return self.made(
            FunctionCallNode(
                struct.name,
                [
                    self.part(self.member_type(member), [], member.value)
                    for member in self.fields(struct)
                ],
            )
        )

    def default_value(self, kind):
        """The value ``{}`` gives a variable of type ``kind``."""
        element = array_element(kind)
        if element is not None:
            count = self.count(kind)
            if count is None:
                raise ObjectProblem(f"an empty value of the array type '{kind}'")
            return InitializerListNode(
                [self.default_value(element) for _ in range(count)]
            )
        struct = self.struct_of(kind)
        if struct is not None:
            if any(not item.params for item in self.original_constructors(struct)):
                return FunctionCallNode(self.constructor_name(struct), [])
            return self.default_struct(struct)
        kind = self.resolved(kind)
        kind = atomic_element(kind) or kind
        if kind == "bool":
            return "false"
        if kind.endswith("*") or re.search(r"Texture|Buffer|Sampler", kind):
            raise ObjectProblem(f"an empty value of type '{kind}'")
        return CastNode(kind, "0")

    # ------------------------------------------------------------ optional values

    def is_none(self, node):
        return (
            isinstance(node, VariableNode)
            and node.name == "none"
            and not node.vtype
            and self.lookup("none") is None
        )

    def is_optional(self, kind):
        return self.instances.get(self.resolved(kind) or "", ("",))[0] == OPTIONAL

    def optional_element(self, kind):
        return self.instances[self.resolved(kind)][1][0]

    def coerced(self, node, expected):
        if expected is not None and self.is_interface_value(expected):
            return self.interface_value(node, expected)
        node = self.converted_handle(node, expected)
        node = self.base_value(node, expected)
        if expected is None or not self.is_optional(expected):
            return node
        element = self.optional_element(expected)
        name = self.resolved(expected)
        if self.is_none(node):
            return FunctionCallNode(name, ["false", self.default_value(element)])
        kind = self.type_of(node)
        if kind == name:
            return node
        if kind is None:
            raise ObjectProblem(
                f"a value for '{OPTIONAL}<{element}>' whose type could not be found"
            )
        if self.is_optional(kind):
            # ``Optional<float>`` from ``Optional<int>`` converts the value.
            if any(
                isinstance(item, (FunctionCallNode, MethodCallNode))
                for item in nodes_below(node)
            ):
                raise ObjectProblem(
                    f"a converted '{OPTIONAL}<{element}>' of a call's result"
                )
            return FunctionCallNode(
                name,
                [
                    MemberAccessNode(copy.deepcopy(node), "hasValue"),
                    FunctionCallNode(element, [MemberAccessNode(node, "value")]),
                ],
            )
        return FunctionCallNode(name, ["true", node])
