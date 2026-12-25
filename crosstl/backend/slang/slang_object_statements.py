"""Slang statements that declare constructed values or write through properties."""

from __future__ import annotations

import copy

from .slang_atomic_type_import import (
    atomic_call,
    atomic_element,
)
from .slang_object_nodes import (
    ObjectProblem,
    is_static,
    nodes_below,
    plain_function,
    reference,
)
from .slang_type_names import (
    array_length,
)
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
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


# Statements that end where they stand, so that code can follow them.
_SIMPLE = (AssignmentNode, FunctionCallNode, MethodCallNode, VariableNode)


# Targets whose memory barriers every invocation of the workgroup must reach.
_NO_FENCES = frozenset({"metal", "webgpu", "wgsl"})


def is_lambda(node):
    return isinstance(node, FunctionCallNode) and node.name == "lambda" and node.args


class StatementImport:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ statements

    def statements(self, items):
        """Rewrite a statement list in place; one statement may become several."""
        if id(items) in self.lowered:
            return
        self.lowered.add(id(items))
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

    def pass_captured(self, node):
        """Call the function a function value stands for, with the values it captured."""
        variable = str(self.lookup(node.name))
        if not variable.startswith("lambda:"):
            return None
        node.name = variable.partition(":")[2]
        node.args = [
            *(reference(item) for item in self.lambdas[node.name]),
            *node.args,
        ]
        return self.functions[node.name][0]

    def function_value(self, variable, node):
        """``let f = (int x) => x * c;`` as a function that also takes the values it captures."""
        parameters = [*node.args[:-1]]
        body = node.args[-1]
        if not isinstance(body, ASTNode) or (
            isinstance(body, VariableNode) and body.vtype
        ):
            raise ObjectProblem("a function expression with a statement body")
        own = {parameter.name for parameter in parameters}
        made, captured = [], {}
        for item in list(nodes_below(body)):
            if isinstance(item, FunctionCallNode) and isinstance(item.name, str):
                self.pass_captured(item)
        for item in nodes_below(body):
            if not isinstance(item, VariableNode) or item.name in own:
                continue
            local = any(item.name in scope for scope in self.scopes[1:])
            if not local:
                if item.name == "this" or (
                    self.receiver is not None
                    and any(m.name == item.name for m in self.receiver.members)
                ):
                    raise ObjectProblem("a function expression that reads its object")
                continue
            if item.name not in captured:
                # The function keeps the value the variable has here.
                kept = VariableNode(self.lookup(item.name), self.temporary())
                made.append(AssignmentNode(kept, reference(item.name)))
                self.declare(kept)
                captured[item.name] = kept
            item.name = captured[item.name].name
        values = [VariableNode(kept.vtype, kept.name) for kept in captured.values()]
        self.scopes.append({})
        for parameter in (*values, *parameters):
            self.declare(parameter)
        kind = self.type_of(body)
        self.scopes.pop()
        if kind is None:
            raise ObjectProblem("a function expression whose result type is not known")
        function = plain_function(
            kind, self.unique(variable.name), [*values, *parameters], [ReturnNode(body)]
        )
        self.functions[function.name] = [function]
        self.written_functions.append(function)
        self.pending.append((self.lower_function, function))
        self.lambdas[function.name] = [kept.name for kept in values]
        self.scopes[-1][variable.name] = f"lambda:{function.name}"
        return made

    def original_constructors(self, struct):
        name = getattr(struct, "constructor_name", None)
        return self.functions.get(name, []) if name else []

    def branch(self, node):
        binding = getattr(node, "if_binding", None)
        if binding is None:
            node.condition = self.expression(node.condition)
            node.if_body = self.block(node.if_body)
            node.else_body = self.block(node.else_body)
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
            call = MethodCallNode(
                reference(name), accessor["set"], [*self.indices(indices), value]
            )
            return [kept, call, *self.write(owner, "=", reference(name), None)]
        return [
            MethodCallNode(
                self.expression(copy.deepcopy(owner)),
                accessor["set"],
                [*self.indices(indices), value],
            )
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
        return MethodCallNode(
            self.expression(copy.deepcopy(owner)),
            accessor["get"],
            self.indices(indices),
        )
