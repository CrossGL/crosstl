"""Slang statements that declare constructed values or write through properties."""

from __future__ import annotations

import copy
import re

from .slang_atomic_type_import import (
    atomic_call,
    atomic_element,
)
from .slang_function_values import is_lambda
from .slang_object_nodes import (
    ObjectProblem,
    is_static,
    nodes_below,
    reference,
)
from .slang_type_names import (
    array_length,
    evaluated,
)
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    DoWhileNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)

__all__ = ["StatementImport"]


def written_condition(node):
    """The source of a condition of literals, or ``None``."""
    if isinstance(node, str):
        return node
    if isinstance(node, VariableNode) and re.fullmatch(r"\d+|true|false", node.name):
        return node.name
    if isinstance(node, UnaryOpNode) and node.op in ("!", "-"):
        inner = written_condition(node.operand)
        return None if inner is None else f"({node.op}{inner})"
    if isinstance(node, BinaryOpNode) and node.op in _FOLDED:
        sides = written_condition(node.left), written_condition(node.right)
        return None if None in sides else f"({sides[0]} {node.op} {sides[1]})"
    return None


_FOLDED = frozenset("== != < > <= >= && || + - *".split())

# Statements that end where they stand, so that code can follow them.
_SIMPLE = (AssignmentNode, FunctionCallNode, MethodCallNode, VariableNode)


# Targets whose memory barriers every invocation of the workgroup must reach.
_NO_FENCES = frozenset({"metal", "webgpu", "wgsl"})


class StatementImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ statements

    def statements(self, items):
        """Rewrite a statement list in place; one statement may become several."""
        if id(items) in self.lowered:
            return
        # block() wraps a single statement in a temporary list. Keep it alive while its
        # identity is in lowered, or a later generic copy can reuse the id and skip its body.
        self.made(items)
        self.scopes.append({})
        written = []
        for item in items:
            previous, self.before = self.before, []
            fences, self.after = self.after, []
            made = self.statement(item)
            if self.after and not isinstance(item, _SIMPLE):
                raise ObjectProblem(
                    "an atomic operation that acquires, in a condition or a returned value"
                )
            written.extend(self.before)
            written.extend(made)
            written.extend(self.after)
            self.before, self.after = previous, fences
        items[:] = written
        # The list is walked again when another field holds it too.
        self.scopes.pop()

    def fence(self, before, after):
        """Put a memory barrier in front of and behind the statement being written."""
        if before or after:
            if self.target in _NO_FENCES:
                raise ObjectProblem(
                    f"a memory order other than MemoryOrder.Relaxed on {self.target}, whose barriers also wait for "
                    "the other invocations, and that"
                )
            if self.before is None:
                raise ObjectProblem("a memory order outside a function")
            for wanted, items in ((before, self.before), (after, self.after)):
                if wanted and not items:
                    items.append(FunctionCallNode("memoryBarrier", []))

    def block(self, body):
        if isinstance(body, list):
            self.statements(body)
            return body
        if isinstance(body, BlockNode):
            self.statements(body.statements)
            return body
        if body is None:
            return None
        items = [body]
        self.statements(items)
        return items[0] if len(items) == 1 else BlockNode(items)

    def statement(self, node):
        if isinstance(node, list):
            made = [item for entry in node for item in self.statement(entry)]
            return [made] if node else [node]
        if isinstance(node, VariableNode) and node.vtype:
            return [self.declaration(node, None)]
        if isinstance(node, AssignmentNode):
            if isinstance(node.left, VariableNode) and node.left.vtype:
                if is_lambda(node.right):
                    return self.function_value(node.left, node.right)
                return [self.declaration(node.left, node)]
            return self.assignment(node)
        if isinstance(node, UnaryOpNode) and node.op.endswith(
            ("INCREMENT", "DECREMENT")
        ):
            return self.step(node)
        if isinstance(node, IfNode):
            return self.branch(node)
        if isinstance(node, ReturnNode):
            if node.value is not None:
                node.value = self.expression(node.value, self.return_type)
            return [node]
        if isinstance(node, BlockNode):
            self.statements(node.statements)
            return [node]
        if isinstance(node, ForNode):
            return self.loop(node)
        if isinstance(node, (WhileNode, DoWhileNode)):
            outside, self.before = self.before, []
            node.condition = self.expression(node.condition)
            if self.before:
                raise ObjectProblem("a loop condition that needs a value of its own")
            self.before = outside
            node.body = self.block(node.body)
            return [node]
        if isinstance(node, MethodCallNode):
            access = self.byte_address_method(node)
            if access is not None and access[0] == "Store":
                return self.typed_store(node, access[1])
        if isinstance(node, StructNode):
            self.structs[node.name] = node
            self.lower_members(node)
            self.lower_struct_methods(node)
            return [node]
        made = self.expression(node)
        return [made] if made is not None else []

    def loop(self, node):
        self.scopes.append({})
        init = node.init
        if init is not None:
            made = self.statement(init)
            node.init = made[0] if len(made) == 1 else made
        outside, self.before = self.before, []
        if node.condition is not None:
            node.condition = self.expression(node.condition)
        if node.update is not None:
            made = self.statement(node.update)
            if len(made) != 1:
                raise ObjectProblem(
                    "a 'for' statement whose last part writes through a property"
                )
            node.update = made[0]
        if self.before:
            raise ObjectProblem("a 'for' statement that needs a value of its own")
        self.before = outside
        node.body = self.block(node.body)
        self.scopes.pop()
        return [node]

    def declaration(self, variable, assignment):
        """A declared variable, with the value its type gives one that the source leaves without."""
        variable.vtype = self.lower_type(variable.vtype)
        self.lower_sizes(variable)
        declared = self.member_type(variable)
        inferred = variable.vtype in ("let", "var", "auto")
        if assignment is None:
            struct = self.struct_of(declared)
            made = variable
            if (
                struct is not None
                and not is_static(variable)
                and any(not item.params for item in self.original_constructors(struct))
            ):
                made = AssignmentNode(
                    variable, FunctionCallNode(self.constructor_name(struct), [])
                )
        else:
            assignment.right = self.expression(
                assignment.right, None if inferred else declared
            )
            if inferred:
                declared = self.type_of(assignment.right)
                if self.struct_of(declared) is not None:
                    variable.vtype = declared
            elif array_length(declared) == "" and isinstance(
                assignment.right, InitializerListNode
            ):
                declared = declared.replace(
                    "[]", f"[{len(assignment.right.elements)}]", 1
                )
            made = assignment
        self.declare(variable, declared)
        return made

    def original_constructors(self, struct):
        name = getattr(struct, "constructor_name", None)
        found = self.functions.get(name, []), self.generic_functions.get(name, [])
        return [*found[0], *found[1]] if name else []

    def known_condition(self, condition):
        """The value of a condition that generic arguments decided, or ``None``."""
        if not self.in_copy:
            return None
        text = condition if isinstance(condition, str) else written_condition(condition)
        return None if text is None else evaluated(text, lambda name: None)

    def branch(self, node):
        binding = getattr(node, "if_binding", None)
        if binding is None:
            node.condition = self.expression(node.condition)
            known = self.known_condition(node.condition)
            if known is not None:
                # The other branch may not even be valid for the types of this copy.
                chosen = node.if_body if known else node.else_body
                chosen = [] if chosen is None else chosen
                if isinstance(chosen, IfNode):
                    return self.branch(chosen)
                made = self.block(chosen)
                return [made if isinstance(made, BlockNode) else BlockNode(made)]
            node.if_body = self.block(node.if_body)
            node.else_body = self.block(node.else_body)
            if isinstance(node.else_body, BlockNode):
                node.else_body = node.else_body.statements
            return [node]
        # ``if (let x = find(6))`` binds the value an optional one holds.
        value = self.expression(binding.right)
        kind = self.type_of(value)
        if not self.is_optional(kind):
            raise ObjectProblem("'if (let ...)' with a value that is not an Optional")
        name = self.temporary()
        declared = AssignmentNode(VariableNode(kind, name), value)
        self.declare(declared.left)
        node.if_binding = None
        node.condition = MemberAccessNode(reference(name), "hasValue")
        bound = VariableNode(self.optional_element(kind), binding.left.name)
        body = node.if_body if isinstance(node.if_body, list) else [node.if_body]
        node.if_body = [
            AssignmentNode(bound, MemberAccessNode(reference(name), "value")),
            *body,
        ]
        self.statements(node.if_body)
        node.else_body = self.block(node.else_body)
        return [BlockNode([declared, node])]

    def temporary(self):
        self.temporaries += 1
        return self.unique(f"value_{self.temporaries}_")

    # ------------------------------------------------------------ writes

    def assignment(self, node):
        kind = self.type_of(node.left)
        element = atomic_element(kind)
        if element is not None:
            return [
                atomic_call(
                    node.operator,
                    self.expression(node.left),
                    [node.right],
                    element,
                    self,
                )
            ]
        value = self.expression(node.right, kind)
        operator = node.operator
        if operator != "=":
            overload = self.operator_call(operator[:-1], [node.left, value])
            if overload is not None:
                value, operator = overload, "="
        return self.write(node.left, operator, value, node)

    def step(self, node):
        kind = self.type_of(node.operand)
        element = atomic_element(kind)
        if element is not None:
            operator = "+=" if node.op.endswith("INCREMENT") else "-="
            return [
                atomic_call(
                    operator, self.expression(node.operand), ["1"], element, self
                )
            ]
        if self.accessor(node.operand) is None:
            node.operand = self.expression(node.operand)
            return [node]
        operator = "+=" if node.op.endswith("INCREMENT") else "-="
        return self.write(node.operand, operator, "1", None)

    def write(self, target, operator, value, node):
        """The statements that store ``value`` in ``target``, through a setter where the path holds a property."""
        path = target
        steps = []
        while self.accessor(path) is None:
            if isinstance(path, (MemberAccessNode, ArrayAccessNode)):
                steps.append(path)
                path = path.object if isinstance(path, MemberAccessNode) else path.array
                continue
            target = self.expression(target)
            if node is None:
                return [AssignmentNode(target, value, operator)]
            node.left, node.right, node.operator = target, value, operator
            return [node]
        owner, accessor, indices = self.accessor(path)
        if "set" not in accessor:
            raise ObjectProblem("a write to a property or subscript without a setter")
        self.refuse_repeated(owner, indices, twice=bool(steps) or operator != "=")
        if not steps:
            if operator != "=":
                current = self.read_accessor(owner, accessor, indices)
                combined = self.operator_call(operator[:-1], [current, value])
                value = combined or BinaryOpNode(current, operator[:-1], value)
            elif getattr(node, "right", None) is not None and node is not None:
                value = self.coerced(value, accessor["type"])
            return self.store(owner, accessor, indices, value)
        # ``s.half.x = 3`` reads the property, changes a part of it and stores it again.
        name = self.temporary()
        kept = VariableNode(accessor["type"], name)
        changed = reference(name)
        for step in reversed(steps):
            changed = (
                MemberAccessNode(changed, step.member)
                if isinstance(step, MemberAccessNode)
                else ArrayAccessNode(changed, self.expression(step.index))
            )
        return [
            AssignmentNode(kept, self.read_accessor(owner, accessor, indices)),
            AssignmentNode(changed, value, operator),
            *self.store(owner, accessor, indices, reference(name)),
        ]

    def refuse_repeated(self, owner, indices, twice):
        if not twice:
            return
        for text in (owner, *indices):
            if any(
                isinstance(item, (FunctionCallNode, MethodCallNode, AssignmentNode))
                or (isinstance(item, UnaryOpNode) and "CREMENT" in item.op)
                for item in nodes_below(text)
            ):
                raise ObjectProblem(
                    "a write through a property whose path calls a function, which would run twice"
                )

    def store(self, owner, accessor, indices, value):
        if self.accessor(owner) is not None or self.accessor_above(owner):
            # The object is itself a property's value: change a copy and store that.
            name = self.temporary()
            kept = AssignmentNode(
                VariableNode(self.type_of(owner), name),
                self.expression(copy.deepcopy(owner)),
            )
            self.declare(kept.left)
            call = self.accessor_call(
                reference(name), accessor, "set", [*self.indices(indices), value]
            )
            return [kept, call, *self.write(owner, "=", reference(name), None)]
        return [
            self.accessor_call(owner, accessor, "set", [*self.indices(indices), value])
        ]

    def accessor_above(self, node):
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            node = node.object if isinstance(node, MemberAccessNode) else node.array
            if self.accessor(node) is not None:
                return True
        return False

    def indices(self, indices):
        return [self.expression(copy.deepcopy(index)) for index in indices]

    def read_accessor(self, owner, accessor, indices):
        if "get" not in accessor:
            raise ObjectProblem("a read of a property or subscript without a getter")
        return self.accessor_call(owner, accessor, "get", self.indices(indices))

    def accessor_call(self, owner, accessor, kind, arguments):
        made = None
        if accessor.get("generic") is not None:
            made = self.copy_call(accessor[kind], arguments, accessor["generic"])
        return MethodCallNode(
            self.expression(copy.deepcopy(owner)),
            accessor[kind] if made is None else made.name,
            arguments,
        )
