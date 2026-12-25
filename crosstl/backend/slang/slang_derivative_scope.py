"""What both modes of Slang's automatic differentiation share: names, types and the functions a body calls."""

from __future__ import annotations

import copy

from .slang_object_nodes import (
    ObjectProblem,
    is_static,
    nodes_below,
    reference,
    texts,
)
from .slang_type_names import literal_type, vector_parts
from .SlangAst import (
    ArrayAccessNode,
    BlockNode,
    CastNode,
    FunctionCallNode,
    MemberAccessNode,
    MethodCallNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = ["DerivativeScope", "root_of"]


def root_of(node):
    """The variable at the start of the path ``node``, or ``None`` when it is not a path."""
    while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
        node = node.object if isinstance(node, MemberAccessNode) else node.array
    return node if isinstance(node, VariableNode) and not node.vtype else None


class DerivativeScope:
    """The names of one derivative and the types of its expressions."""

    def __init__(self, importer, function, made):
        self.importer = importer
        self.function = function
        self.made = made
        body = function.body
        if isinstance(body, BlockNode):
            body = body.statements
        self.body = copy.deepcopy(body)
        self.taken = set(texts([self.body, function.params, made.params], set()))
        self.taken |= importer.names
        self.saved = importer.scopes, importer.receiver
        importer.receiver = None
        importer.scopes = [importer.scopes[0], {}]
        for parameter in function.params:
            importer.declare(parameter)

    def close(self):
        self.importer.scopes, self.importer.receiver = self.saved

    def fresh(self, base):
        name, count = base, 1
        while name in self.taken:
            count += 1
            name = f"{base}_{count}"
        self.taken.add(name)
        return name

    def declare(self, name, kind):
        self.importer.scopes[-1][name] = kind

    def kind(self, node):
        return self.importer.type_of(node)

    def differential(self, kind):
        return self.importer.differential(kind)

    def zero(self, kind):
        return self.importer.zero_differential(kind)

    def needed_kind(self, node):
        kind = self.kind(node)
        if kind is None:
            raise ObjectProblem(
                f"an expression of unknown type in the derivative of '{self.function.name}'"
            )
        return kind

    def is_local(self, name):
        return name in self.importer.scopes[-1]

    # ------------------------------------------------------------ calls

    def called(self, node):
        """``(function, arguments)`` for a call of a function or method of the module, or ``None``."""
        importer = self.importer
        if isinstance(node, MethodCallNode):
            struct = importer.struct_of(
                importer.container_element(self.kind(node.object))
            )
            if struct is None:
                return None
            method = self.chosen(
                [item for item in struct.methods if item.name == node.method], node.args
            )
            if method is None:
                return None
            function = importer.free_method(struct, method)
            own = [] if is_static(method) else [node.object]
            return function, [*own, *node.args]
        if not isinstance(node, FunctionCallNode):
            return None
        name = str(node.name)
        head, _, method = name.rpartition("::")
        struct = importer.struct_of(head) if head else None
        if struct is not None:
            found = self.chosen(
                [item for item in struct.methods if item.name == method], node.args
            )
            return found and (importer.free_method(struct, found), list(node.args))
        found = self.chosen(importer.functions.get(name, []), node.args)
        return found and (found, list(node.args))

    def chosen(self, functions, arguments):
        fitting = [
            item
            for item in functions
            if sum(parameter.value is None for parameter in item.params)
            <= len(arguments)
            <= len(item.params)
        ]
        if len(fitting) > 1:
            kinds = [self.kind(item) for item in arguments]
            exact = [
                item
                for item in fitting
                if all(
                    kind == self.importer.resolved(self.importer.member_type(parameter))
                    for kind, parameter in zip(kinds, item.params)
                )
            ]
            if len(exact) != 1:
                raise ObjectProblem(
                    f"the derivative of a call of '{fitting[0].name}', which has several definitions that fit"
                )
            return exact[0]
        return fitting[0] if fitting else None

    def converted_call(self, node):
        """``(kind, parts)`` when ``node`` builds a value of ``kind`` from ``parts``: ``float3(a, b)``, ``(half)x``."""
        if isinstance(node, CastNode):
            return self.importer.resolved(node.target_type), [node.expression]
        if isinstance(node, VectorConstructorNode):
            return self.importer.resolved(node.type_name), list(node.args)
        if isinstance(node, FunctionCallNode):
            struct = self.importer.struct_of(str(node.name))
            if struct is not None:
                return struct.name, list(node.args)
            if self.importer.differential(str(node.name)) is not None:
                return str(node.name), list(node.args)
        return None

    def scalar_of(self, kind):
        parts = vector_parts(kind)
        return parts[0] if parts else kind

    def is_constant(self, node):
        return isinstance(node, str) and literal_type(node) is not None


def is_plain(node):
    """Whether ``node`` may be written twice: a literal or a path without calls."""
    return isinstance(node, str) or (
        root_of(node) is not None
        and not any(
            isinstance(item, (FunctionCallNode, MethodCallNode))
            for item in nodes_below(node)
        )
    )


def named(name):
    return reference(name)
