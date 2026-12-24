"""Conservative return dependencies for resolved, read-only value helpers."""

from dataclasses import dataclass

from ..arithmetic_conversions import source_integer_shape, target_arithmetic_type
from ..ast import (
    ArrayAccessNode,
    ArrayType,
    AssignmentNode,
    BinaryOpNode,
    BlockNode,
    CastNode,
    ConstructorNode,
    ExpressionStatementNode,
    ForNode,
    FunctionCallNode,
    IdentifierNode,
    IfNode,
    LiteralNode,
    MatrixType,
    MemberAccessNode,
    NamedType,
    PointerType,
    PrimitiveType,
    ReferenceType,
    ReturnNode,
    SwizzleNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorType,
    WhileNode,
)

# Writes a summary follows on values and records the function owns.
_OWNED_WRITES = frozenset(
    {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}
)
_OWNED_STEPS = frozenset(
    {"++", "--", "PRE_INCREMENT", "POST_INCREMENT", "PRE_DECREMENT", "POST_DECREMENT"}
)
# CrossGL spellings of the 16-bit floating scalars. They hold plain values
# like the 32-bit types ``target_arithmetic_type`` names.
_NARROW_FLOAT_VALUES = frozenset({"half", "f16", "float16", "bfloat16"})


@dataclass(frozen=True)
class _StorageDependency:
    parameter: int


def storage_load_call(name, arguments):
    """Whether an unshadowed call spells ``buffer_load(resource, index)``.

    Front ends such as Metal's lower each structured-buffer element read to
    this builtin. Callers first exclude user functions of the same name.
    """
    return (
        name == "buffer_load"
        and len(arguments) == 2
        and isinstance(arguments[0], IdentifierNode)
    )


class UniformReturnAnalysis:
    """Prove body purity separately from uniformity at an individual call.

    Resolved calls and builtin identities come from the target's source-overload
    analysis. Summaries contain formal parameter positions, never caller facts.
    Storage dependencies must resolve to immutable bindings at each caller.
    A read-only storage view alone is not immutable storage. Unknown statements,
    global reads, escapes and recursion fail closed.

    ``reachable(body)``, when given, yields the nodes of a function body that
    can run, so that the target's proven-dead code, whose calls it never
    resolves, cannot defeat a storage-use proof; by default every node counts.
    """

    def __init__(
        self,
        resolved_calls,
        pure_builtin_calls,
        structs=None,
        storage_loads=(),
        *,
        constants=(),
        reachable=None,
    ):
        self.resolved_calls = resolved_calls
        self.pure_builtin_calls = pure_builtin_calls
        self.structs = structs or {}
        self.storage_loads = frozenset(storage_loads)
        # Program-scope names every invocation reads alike, such as constants
        # and specialization constants. A helper's read of one adds no
        # dependency unless a parameter or local shadows it.
        self.constants = frozenset(constants)
        self.reachable = reachable
        self.summaries = {}
        self.visiting = set()
        self.resource_effects = {}
        self.resource_visiting = set()

    def storage_load(self, node):
        """Return ``(resource, index)`` for a builtin element read of a resource.

        ``storage_loads`` holds the ids of calls the target resolved to the
        CrossGL builtin ``buffer_load(resource, index)``, which reads like
        ``resource[index]``; a user function of that name is not one.
        Dereferencing a resource, as Metal's ``params->field`` imports to
        ``(*params).field``, reads its first element like ``resource[0]``.
        Callers still decide whether the identifier names a resource.
        """
        if (
            isinstance(node, UnaryOpNode)
            and node.operator == "*"
            and isinstance(node.operand, IdentifierNode)
        ):
            return node.operand, LiteralNode(0, PrimitiveType("int"))
        if not isinstance(node, FunctionCallNode) or id(node) not in self.storage_loads:
            return None
        resource, index = node.arguments
        return resource, index

    def pointer_argument_write_roots(self, argument, source_types):
        """Separate addressed storage from effect-free address calculations.

        Types belong to the call's lexical scope. Unknown pointer producers,
        casts and effectful selectors retain the caller's conservative fallback.
        This does not establish purity of the callee or immutability of aliases.
        """
        values = {
            name: frozenset()
            for name, type_ in source_types.items()
            if self.value_type(
                type_.referenced_type if isinstance(type_, ReferenceType) else type_
            )
            and not isinstance(type_, ArrayType)
        }

        def value_only(expression):
            return self._expression(expression, values, frozenset()) is not None

        def buffer_type(type_):
            return (
                isinstance(type_, NamedType)
                and type_.name in {"StructuredBuffer", "RWStructuredBuffer"}
                and len(type_.generic_args) == 1
            )

        def lvalue(expression):
            if isinstance(expression, IdentifierNode):
                type_ = source_types.get(expression.name)
                return (type_, {expression.name}) if type_ is not None else (None, None)
            if isinstance(expression, (ArrayAccessNode, MemberAccessNode)):
                owner = (
                    expression.array_expr
                    if isinstance(expression, ArrayAccessNode)
                    else expression.object_expr
                )
                type_, roots = lvalue(owner)
                if isinstance(type_, ReferenceType):
                    type_ = type_.referenced_type
                if isinstance(expression, ArrayAccessNode):
                    if not value_only(expression.index_expr):
                        return None, None
                    if isinstance(type_, ArrayType):
                        return type_.element_type, roots
                    if isinstance(type_, PointerType):
                        return type_.pointee_type, roots
                    if buffer_type(type_):
                        return type_.generic_args[0], roots
                elif isinstance(type_, NamedType) and type_.name in self.structs:
                    for member in self.structs[type_.name].members:
                        if member.name == expression.member:
                            return member.member_type, roots
            return None, None

        def pointer_roots(expression):
            type_, roots = lvalue(expression)
            if isinstance(type_, (PointerType, ArrayType)) or buffer_type(type_):
                return roots
            if isinstance(expression, UnaryOpNode) and expression.operator == "&":
                return lvalue(expression.operand)[1]
            if isinstance(expression, BinaryOpNode) and expression.operator in {
                "+",
                "-",
            }:
                left = pointer_roots(expression.left)
                if left is not None and value_only(expression.right):
                    return left
                if expression.operator == "+" and value_only(expression.left):
                    return pointer_roots(expression.right)
            if isinstance(expression, TernaryOpNode) and value_only(
                expression.condition
            ):
                left = pointer_roots(expression.true_expr)
                right = pointer_roots(expression.false_expr)
                if left is not None and right is not None:
                    return left | right
            return None

        return pointer_roots(argument)

    def read_only_resource_parameter(self, function, index):
        """Check each use of a storage parameter, including forwarding calls.

        A read-only type is necessary, not sufficient: casts, reference escapes,
        aliases, unknown calls and recursion cannot establish this proof.
        """
        key = (id(function), index)
        if key in self.resource_visiting:
            return False
        if key in self.resource_effects:
            return self.resource_effects[key]
        if function.body is None or index >= len(function.parameters):
            return False
        parameter = function.parameters[index]
        if not self.resource_type(parameter.param_type, parameter) or self._qualified(
            parameter, {"out", "inout"}
        ):
            return False
        self.resource_visiting.add(key)
        try:
            result = self._resource_uses_are_reads(function, parameter)
            self.resource_effects[key] = result
            return result
        finally:
            self.resource_visiting.remove(key)

    def _resource_uses_are_reads(self, function, parameter):
        parents = {}
        roots = function.body if isinstance(function.body, list) else [function.body]
        if any(not hasattr(root, "walk") for root in roots):
            return False
        nodes = [node for root in roots for node in root.walk()]
        for node in nodes:
            if isinstance(node, VariableNode) and node.name == parameter.name:
                return False
            for child in node.child_nodes():
                parents.setdefault(id(child), []).append(node)

        def call_argument_is_read(call, child, resource):
            indices = [
                i for i, argument in enumerate(call.arguments) if argument is child
            ]
            if not indices:
                return False
            if self.storage_load(call) is not None:
                return indices == [0 if resource else 1]
            callee = self.resolved_calls.get(id(call))
            if callee is None:
                return not resource and id(call) in self.pure_builtin_calls
            for index in indices:
                if index >= len(callee.parameters):
                    return False
                if resource:
                    if not self.read_only_resource_parameter(callee, index):
                        return False
                else:
                    formal = callee.parameters[index]
                    if not self.value_type(formal.param_type) or self._qualified(
                        formal, {"out", "inout"}
                    ):
                        return False
            return True

        def read_use(child, resource):
            owners = parents.get(id(child), [])
            if not owners:
                return False
            for owner in owners:
                if isinstance(owner, FunctionCallNode):
                    if not call_argument_is_read(owner, child, resource):
                        return False
                elif resource:
                    if not (
                        isinstance(owner, ArrayAccessNode)
                        and owner.array_expr is child
                        and read_use(owner, False)
                    ):
                        return False
                elif isinstance(
                    owner, (MemberAccessNode, SwizzleNode, BinaryOpNode, TernaryOpNode)
                ):
                    if not read_use(owner, False):
                        return False
                elif isinstance(owner, UnaryOpNode) and owner.operator in {
                    "+",
                    "-",
                    "!",
                    "~",
                }:
                    if not read_use(owner, False):
                        return False
                elif isinstance(owner, CastNode) and self.value_type(owner.target_type):
                    if not read_use(owner, False):
                        return False
                elif isinstance(owner, VariableNode):
                    if owner.initial_value is not child or not self.value_type(
                        owner.var_type
                    ):
                        return False
                elif isinstance(owner, AssignmentNode):
                    if owner.value is not child:
                        return False
                elif isinstance(owner, ReturnNode):
                    if not self.value_type(function.return_type):
                        return False
                elif isinstance(owner, IfNode):
                    if (
                        child is not owner.condition
                        and child not in owner.else_if_conditions
                    ):
                        return False
                else:
                    return False
            return True

        # A use in code that cannot run neither reads nor writes its storage.
        live = (
            None
            if self.reachable is None
            else {id(node) for node in self.reachable(function.body)}
        )
        return all(
            read_use(node, True)
            for node in nodes
            if isinstance(node, IdentifierNode)
            and node.name == parameter.name
            and (live is None or id(node) in live)
        )

    @staticmethod
    def _qualified(node, excluded):
        qualifiers = [
            *getattr(node, "qualifiers", []),
            *getattr(node, "resource_qualifiers", []),
            *getattr(node, "attributes", []),
        ]
        return any(str(getattr(q, "name", q)).lower() in excluded for q in qualifiers)

    @staticmethod
    def storage_read_dependencies(call):
        """Dependencies of a resource-aggregate load with proven origins.

        The lowering emits ``load(reference, index, bindings...)``, which
        returns ``binding[reference.offset + index]`` for the binding the
        reference's identity selects. ``call.storage_reads`` names the bindings
        the proven origins allow, so the result depends on the reference, the
        index and only those bindings. Any other spelling fails closed.
        """
        reads = getattr(call, "storage_reads", None)
        if reads is None:
            return None
        positions = [
            index
            for index, argument in enumerate(call.arguments)
            if isinstance(argument, IdentifierNode) and argument.name in reads
        ]
        if (
            not reads
            or len(positions) != len(reads)
            or len(set(reads)) != len(reads)
            or min(positions) < 2
        ):
            return None
        return frozenset({0, 1, *(_StorageDependency(index) for index in positions)})

    def dependencies(self, call):
        """Return the required argument positions, or None without a proof."""
        if getattr(call, "storage_reads", None) is not None:
            return self.storage_read_dependencies(call)
        if id(call) in self.pure_builtin_calls:
            return frozenset(range(len(call.arguments)))
        function = self.resolved_calls.get(id(call))
        if function is None or len(function.parameters) != len(call.arguments):
            return None
        key = id(function)
        if key in self.visiting:
            return None
        if key not in self.summaries:
            self.visiting.add(key)
            try:
                self.summaries[key] = self._function(function)
            finally:
                self.visiting.remove(key)
        return self.summaries[key]

    def uniform_arguments(self, call, resources=frozenset()):
        """Select dependencies only when every argument is itself effect-free."""
        dependencies = self.dependencies(call)
        if dependencies is None:
            return None
        for argument in call.arguments:
            names = {
                node.name: frozenset()
                for node in argument.walk()
                if isinstance(node, IdentifierNode)
            }
            if self._expression(argument, names, resources) is None:
                return None
        required = set()
        for dependency in dependencies:
            if isinstance(dependency, _StorageDependency):
                argument = call.arguments[dependency.parameter]
                if (
                    not isinstance(argument, IdentifierNode)
                    or argument.name not in resources
                ):
                    return None
                required.add(dependency.parameter)
            else:
                required.add(dependency)
        return [call.arguments[index] for index in sorted(required)]

    def resource_type(self, type_, owner=None, *, read_only=True):
        if isinstance(type_, PointerType):
            source_read_only = type_.address_space == "constant" or any(
                self._qualified(node, {"const", "readonly", "constant"})
                for node in (type_, owner)
            )
            access = type_.access_mode or ("read" if source_read_only else "read_write")
            return (
                type_.address_space in {"constant", "device", "global", "storage"}
                and access in ({"read"} if read_only else {"read", "read_write"})
                and (not read_only or source_read_only or not type_.is_mutable)
                and self.value_type(type_.pointee_type)
                and not self._qualified(type_, {"volatile", "coherent", "writeonly"})
                and not self._qualified(owner, {"volatile", "coherent", "writeonly"})
                and not getattr(owner, "resource_qualifiers", None)
            )
        return (
            isinstance(type_, NamedType)
            and type_.name in (
                {"StructuredBuffer"}
                if read_only
                else {"StructuredBuffer", "RWStructuredBuffer"}
            )
            and len(type_.generic_args) == 1
            and self.value_type(type_.generic_args[0])
            and not self._qualified(type_, {"volatile", "coherent"})
            and not self._qualified(owner, {"volatile", "coherent", "writeonly"})
            and not getattr(owner, "resource_qualifiers", None)
        )

    def value_type(self, type_, visiting=frozenset()):
        if isinstance(type_, (PointerType, ReferenceType)) or self._qualified(
            type_, {"volatile"}
        ):
            return False
        if isinstance(type_, (ArrayType, VectorType, MatrixType)):
            return self.value_type(type_.element_type, visiting)
        name = type_ if isinstance(type_, str) else getattr(type_, "name", None)
        if (
            target_arithmetic_type(name) is not None
            or name in {"min16int", "min16uint"}
            or name in _NARROW_FLOAT_VALUES
            or (
                isinstance(name, str)
                and name.isidentifier()
                and source_integer_shape(name) is not None
            )
        ):
            return True
        if name in visiting or name not in self.structs:
            return False
        return all(
            not self._qualified(member, {"volatile", "static"})
            and self.value_type(member.member_type, visiting | {name})
            for member in self.structs[name].members
        )

    def _function(self, function):
        if (
            function.body is None
            or not self.value_type(function.return_type)
            or self._qualified(function, {"volatile"})
            or any(
                self._qualified(parameter, {"volatile", "out", "inout"})
                or self._qualified(parameter.param_type, {"volatile"})
                for parameter in function.parameters
            )
        ):
            return None
        # A constant a parameter or any local shares a name with stays unknown.
        shadowed = {parameter.name for parameter in function.parameters}
        bodies = function.body if isinstance(function.body, list) else [function.body]
        shadowed.update(
            node.name
            for body in bodies
            for node in body.walk()
            if isinstance(node, VariableNode)
        )
        names = {name: frozenset() for name in self.constants - shadowed}
        names.update(
            (parameter.name, frozenset({index}))
            for index, parameter in enumerate(function.parameters)
            if self.value_type(
                parameter.param_type.referenced_type
                if isinstance(parameter.param_type, ReferenceType)
                else parameter.param_type
            )
        )
        resources = set()
        for index, parameter in enumerate(function.parameters):
            if self.resource_type(parameter.param_type, parameter, read_only=False):
                if self.resource_type(parameter.param_type, parameter):
                    resources.add(parameter.name)
                names[parameter.name] = frozenset({_StorageDependency(index)})
        # By-value parameters the body may update in place.
        owned = {
            parameter.name
            for parameter in function.parameters
            if not isinstance(parameter.param_type, ReferenceType)
            and parameter.name in names
            and not self.resource_type(parameter.param_type, parameter, read_only=False)
        }
        result = self._block(function.body, names, resources, owned)
        return result[0] if result is not None and result[1] else None

    @staticmethod
    def _write_root(target):
        """The identifier ``name`` or a ``.`` member chain like ``view.offset`` writes."""
        while isinstance(target, MemberAccessNode):
            target = target.object_expr
        return target.name if isinstance(target, IdentifierNode) else None

    def _loop(self, loop, names, resources, owned):
        """Dependencies of a ``for`` or ``while`` loop over owned values.

        Every invocation given the same values runs the same trips, so the
        loop's values depend only on what its header and body read. Summaries
        are unions over every expression, so one pass covers each trip.
        """
        names = dict(names)
        owned = set(owned)
        used = frozenset()
        init = getattr(loop, "init", None)
        if isinstance(init, ExpressionStatementNode):
            init = init.expression
        if isinstance(init, VariableNode):
            if (
                init.name in names
                or init.initial_value is None
                or not self.value_type(init.var_type)
                or self._qualified(
                    init, {"volatile", "static", "shared", "groupshared"}
                )
            ):
                return None
            used = self._expression(init.initial_value, names, resources)
            if used is None:
                return None
            names[init.name] = used
            owned.add(init.name)
        elif init is not None:
            result = self._block([init], names, resources, owned)
            if result is None:
                return None
            used = result[0]
        condition = (
            frozenset()
            if loop.condition is None
            else self._expression(loop.condition, names, resources)
        )
        update = getattr(loop, "update", None)
        parts = [
            self._block(loop.body, names, resources, owned),
            (
                (frozenset(), False)
                if update is None
                else self._block([update], names, resources, owned)
            ),
        ]
        if condition is None or any(part is None for part in parts):
            return None
        return used | condition | parts[0][0] | parts[1][0]

    def _block(self, body, names, resources, owned=frozenset()):
        """Summarize ``body``; ``owned`` names the values it may update.

        Owned values are by-value parameters and initialized locals. Every
        expression's dependencies join the summary, so a write in a nested
        block or a loop needs no flow back into the enclosing scope.
        """
        statements = body.statements if isinstance(body, BlockNode) else body
        if not isinstance(statements, list):
            statements = [] if statements is None else [statements]
        names = dict(names)
        resources = set(resources)
        owned = set(owned)
        pending = {}
        dependencies = frozenset()
        returned = False
        for statement in statements:
            if returned:
                return None
            if isinstance(statement, ExpressionStatementNode):
                statement = statement.expression
            if isinstance(statement, VariableNode):
                if (
                    statement.name in names
                    or statement.name in pending
                    or self._qualified(
                        statement, {"volatile", "static", "shared", "groupshared"}
                    )
                ):
                    return None
                resource = self.resource_type(statement.var_type, statement)
                if not resource and not self.value_type(statement.var_type):
                    return None
                if resource:
                    if (
                        not isinstance(statement.initial_value, IdentifierNode)
                        or statement.initial_value.name not in resources
                    ):
                        return None
                    resources.add(statement.name)
                if statement.initial_value is None:
                    struct = self.structs.get(getattr(statement.var_type, "name", None))
                    if struct is None or not struct.members:
                        return None
                    pending[statement.name] = (
                        {member.name for member in struct.members},
                        set(),
                        frozenset(),
                    )
                    continue
                used = self._expression(statement.initial_value, names, resources)
                if used is None:
                    return None
                names[statement.name] = used
                if not resource:
                    owned.add(statement.name)
            elif (
                isinstance(statement, AssignmentNode)
                and isinstance(statement.target, (IdentifierNode, MemberAccessNode))
                and self._write_root(statement.target) in owned
                and self._write_root(statement.target) in names
                and statement.operator in _OWNED_WRITES
            ):
                # ``loc += step;`` or ``view.offset += index;``: the value now
                # also depends on what the write reads.
                name = self._write_root(statement.target)
                used = self._expression(statement.value, names, resources)
                if used is None:
                    return None
                names[name] = names[name] | used
            elif (
                isinstance(statement, UnaryOpNode)
                and statement.operator in _OWNED_STEPS
                and isinstance(statement.operand, IdentifierNode)
                and statement.operand.name in owned
                and statement.operand.name in names
            ):
                used = names[statement.operand.name]
            elif isinstance(statement, (ForNode, WhileNode)):
                if pending:
                    return None
                used = self._loop(statement, names, resources, owned)
            elif isinstance(statement, AssignmentNode):
                target = statement.target
                if (
                    statement.operator != "="
                    or not isinstance(target, MemberAccessNode)
                    or not isinstance(target.object_expr, IdentifierNode)
                    or target.object_expr.name not in pending
                ):
                    return None
                name = target.object_expr.name
                fields, initialized, prior = pending[name]
                if target.member not in fields or target.member in initialized:
                    return None
                used = self._expression(statement.value, names, resources)
                if used is None:
                    return None
                initialized = initialized | {target.member}
                prior |= used
                pending[name] = fields, initialized, prior
                if initialized == fields:
                    names[name] = prior
                    owned.add(name)
                    del pending[name]
            elif isinstance(statement, ReturnNode):
                used = self._expression(statement.value, names, resources)
                returned = True
            elif isinstance(statement, BlockNode):
                if pending:
                    return None
                result = self._block(statement, names, resources, owned)
                if result is None:
                    return None
                used, returned = result
            elif isinstance(statement, IfNode):
                if pending:
                    return None
                conditions = [statement.condition, *statement.else_if_conditions]
                branches = [
                    statement.then_branch,
                    *statement.else_if_bodies,
                    statement.else_branch,
                ]
                condition_deps = [
                    self._expression(value, names, resources) for value in conditions
                ]
                results = [
                    self._block(branch, names, resources, owned) for branch in branches
                ]
                if any(value is None for value in [*condition_deps, *results]):
                    return None
                used = frozenset().union(
                    *condition_deps, *(result[0] for result in results)
                )
                returned = all(result[1] for result in results)
            else:
                return None
            if used is None:
                return None
            dependencies |= used
        return None if pending else (dependencies, returned)

    def _expression(self, node, names, resources):
        if isinstance(node, LiteralNode):
            return frozenset()
        if isinstance(node, IdentifierNode):
            return names.get(node.name)
        load = self.storage_load(node)
        if isinstance(node, ArrayAccessNode) or load is not None:
            base, index = load or (node.array_expr, node.index_expr)
            if not isinstance(base, IdentifierNode) or base.name not in resources:
                return None
            children = [base, index]
        elif isinstance(node, MemberAccessNode):
            children = [node.object_expr]
        elif isinstance(node, SwizzleNode):
            children = [node.vector_expr]
        elif isinstance(node, ConstructorNode):
            children = [*node.arguments, *node.named_arguments.values()]
        elif isinstance(node, CastNode):
            if isinstance(node.target_type, (PointerType, ReferenceType)):
                return None
            children = [node.expression]
        elif isinstance(node, BinaryOpNode):
            children = [node.left, node.right]
        elif isinstance(node, UnaryOpNode) and node.operator in {"+", "-", "!", "~"}:
            children = [node.operand]
        elif isinstance(node, TernaryOpNode):
            children = [node.condition, node.true_expr, node.false_expr]
        elif isinstance(node, FunctionCallNode):
            dependencies = self.dependencies(node)
            if dependencies is None:
                return None
            arguments = [
                self._expression(argument, names, resources)
                for argument in node.arguments
            ]
            if any(argument is None for argument in arguments):
                return None
            required = []
            for dependency in dependencies:
                if isinstance(dependency, _StorageDependency):
                    argument = node.arguments[dependency.parameter]
                    if (
                        not isinstance(argument, IdentifierNode)
                        or argument.name not in resources
                    ):
                        return None
                    required.append(arguments[dependency.parameter])
                else:
                    required.append(arguments[dependency])
            return frozenset().union(*required)
        else:
            return None
        dependencies = [self._expression(child, names, resources) for child in children]
        if any(value is None for value in dependencies):
            return None
        return frozenset().union(*dependencies)
