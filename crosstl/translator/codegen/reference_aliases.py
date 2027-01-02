"""Preserve identical source references across value-result call boundaries."""

from copy import copy, deepcopy

from ..ast import (
    AST_CHILD_FIELD_EXCLUSIONS,
    ArrayAccessNode,
    ASTNode,
    BinaryOpNode,
    BlockNode,
    ConstantNode,
    ForInNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    IdentifierPatternNode,
    LambdaNode,
    LiteralNode,
    MatchArmNode,
    MemberAccessNode,
    PointerType,
    ReferenceType,
    SwizzleNode,
    TypeNode,
    UnaryOpNode,
    VariableNode,
)


class ReferenceAliasError(ValueError):
    """A source-reference call cannot retain shared storage identity."""

    project_diagnostic_code = "project.translate.reference-alias-unsupported"
    missing_capabilities = ("reference-alias-lowering",)

    def __init__(self, reason, node):
        super().__init__(f"Cannot preserve shared source references: {reason}")
        self.reason = reason
        self.source_location = getattr(node, "source_location", None)


def _reference(parameter):
    qualifiers = set(parameter.qualifiers or ())
    value = parameter.param_type
    if isinstance(value, ReferenceType):
        value = value.referenced_type
        reference = True
    else:
        reference = "thread" in qualifiers and bool(qualifiers & {"in", "out", "inout"})
    return reference and not isinstance(value, PointerType)


def _writable(parameter):
    qualifiers = set(parameter.qualifiers or ())
    if qualifiers & {"const", "constant", "readonly", "in"}:
        return False
    return bool(qualifiers & {"out", "inout"}) or (
        isinstance(parameter.param_type, ReferenceType)
        and parameter.param_type.is_mutable
    )


def _can_share_references(function):
    if function.generic_params:
        return False
    references = [p for p in function.parameters if _reference(p)]
    return len(references) > 1 and any(_writable(p) for p in references)


def structural_key(value):
    """Compare structure without locations, annotations or metadata backlinks."""
    if isinstance(value, ASTNode):
        return (
            type(value),
            tuple(
                (name, structural_key(child))
                for name, child in vars(value).items()
                if name not in AST_CHILD_FIELD_EXCLUSIONS
            ),
        )
    if isinstance(value, (list, tuple)):
        return tuple(structural_key(child) for child in value)
    if isinstance(value, dict):
        return tuple((name, structural_key(child)) for name, child in value.items())
    return value


def _pure(node):
    if isinstance(node, (IdentifierNode, LiteralNode)):
        return True
    if isinstance(node, MemberAccessNode):
        return _pure(node.object_expr)
    if isinstance(node, SwizzleNode):
        return _pure(node.vector_expr)
    if isinstance(node, ArrayAccessNode):
        return _pure(node.array_expr) and _pure(node.index_expr)
    if isinstance(node, BinaryOpNode):
        return node.operator in {
            "+",
            "-",
            "*",
            "/",
            "%",
            "&",
            "|",
            "^",
            "<<",
            ">>",
            "==",
            "!=",
            "<",
            "<=",
            ">",
            ">=",
            "&&",
            "||",
        } and (_pure(node.left) and _pure(node.right))
    if isinstance(node, UnaryOpNode):
        return node.operator in {"+", "-", "~", "!"} and _pure(node.operand)
    return False


def _location(node):
    return isinstance(
        node, (IdentifierNode, MemberAccessNode, ArrayAccessNode, SwizzleNode)
    ) and _pure(node)


def _constant_offset_index(index, integer_value):
    """Split a pure index into ``(structural base or None, constant offset)``."""
    value = integer_value(index)
    if value is not None:
        return None, value
    if isinstance(index, BinaryOpNode) and index.operator in {"+", "-"}:
        right = integer_value(index.right)
        if right is not None:
            left = _constant_offset_index(index.left, integer_value)
            if left is not None:
                return left[0], left[1] + (right if index.operator == "+" else -right)
        left = integer_value(index.left)
        if left is not None and index.operator == "+":
            base = _constant_offset_index(index.right, integer_value)
            if base is not None:
                return base[0], base[1] + left
    if _pure(index):
        return structural_key(index), 0
    return None


def references_provably_disjoint(first, second, integer_value):
    """Whether two pure element references always name different elements.

    Both references must index the same pure array expression, and their pure
    integer indices must differ by a nonzero constant, as in ``values[j + 1]``
    and ``values[j]``. The indices are evaluated together at one call, so the
    shared base has one value and the elements cannot coincide. The constant
    difference stays below ``2**31`` so it cannot vanish in wrapped 32- or
    64-bit index arithmetic. Anything else, including unrelated variable
    indices, is left to the conservative caller.
    """
    if not (
        isinstance(first, ArrayAccessNode)
        and isinstance(second, ArrayAccessNode)
        and _pure(first)
        and _pure(second)
        and structural_key(first.array_expr) == structural_key(second.array_expr)
    ):
        return False
    return indices_provably_differ(first.index_expr, second.index_expr, integer_value)


def indices_provably_differ(first, second, integer_value):
    """Whether two pure indices, read together, differ by a nonzero constant below ``2**31``."""
    first_index = _constant_offset_index(first, integer_value)
    second_index = _constant_offset_index(second, integer_value)
    return (
        first_index is not None
        and second_index is not None
        and first_index[0] == second_index[0]
        and 0 < abs(first_index[1] - second_index[1]) < 2**31
    )


def _rewrite_field(value, rewrite, memo):
    """Keep repeated fields shared without keeping a recursive closure for each node."""
    if not isinstance(value, (ASTNode, list, tuple, dict)):
        return value
    key = id(value)
    if key not in memo:
        if isinstance(value, ASTNode):
            memo[key] = rewrite(value)
        elif isinstance(value, list):
            memo[key] = [_rewrite_field(child, rewrite, memo) for child in value]
        elif isinstance(value, tuple):
            memo[key] = tuple(_rewrite_field(child, rewrite, memo) for child in value)
        else:
            memo[key] = {
                name: _rewrite_field(child, rewrite, memo)
                for name, child in value.items()
            }
    return memo[key]


class _Lowering:
    def __init__(self, ast):
        self.ast = ast
        self.functions = {}
        calls = []
        for node in ast.walk():
            if isinstance(node, FunctionNode):
                self.functions.setdefault(node.name, []).append(node)
            elif isinstance(node, FunctionCallNode) and len(node.arguments) > 1:
                calls.append(node)
        self.candidates = {
            name: functions[0]
            for name, functions in self.functions.items()
            if len(functions) == 1 and _can_share_references(functions[0])
        }
        # The first specialization must come from a call already in the tree.
        # Rewriting nested calls cannot create a matching pair of locations,
        # since a location must be pure and cannot itself contain a call.
        self.shared_calls = {}
        if self.candidates:
            for node in calls:
                match = self.shared_arguments(node)
                if match:
                    self.shared_calls[node] = match
        self.specializations = {}
        self.created = []

    def fresh(self, stem):
        name = stem
        index = 0
        while name in self.names:
            index += 1
            name = f"{stem}_{index}"
        self.names.add(name)
        return name

    def children(self, node, rewrite):
        result = copy(node)
        # One result per source object, containers included: a node keeps some children under two field names
        # (``FunctionCallNode.arguments`` and ``args``), and two copies of that list would make every walker
        # visit the arguments twice, which doubles the work with every level of nested calls.
        memo = {}

        for name, value in vars(node).items():
            if name not in AST_CHILD_FIELD_EXCLUSIONS:
                setattr(result, name, _rewrite_field(value, rewrite, memo))
        return result

    def rewrite(self, node, bindings):
        if not isinstance(node, ASTNode) or isinstance(node, TypeNode):
            return node
        if isinstance(node, FunctionCallNode) and not bindings:
            match = self.shared_calls.get(node)
            if match and all(_pure(argument) for argument in node.arguments):
                # With no substitutions or nested calls the arguments are final.
                return self.specialize(node, *match)
        if isinstance(node, IdentifierNode) and node.name in bindings:
            result = copy(node)
            result.name = bindings[node.name]
            result.identifier = result.name
            return result
        if isinstance(node, BlockNode):
            scope = dict(bindings)
            result = copy(node)
            result.statements = [
                self.rewrite(child, scope) for child in node.statements
            ]
            return result
        if isinstance(node, ForNode):
            scope = dict(bindings)
            result = copy(node)
            result.init = self.rewrite(node.init, scope)
            result.condition = self.rewrite(node.condition, scope)
            result.update = self.rewrite(node.update, scope)
            result.body = self.rewrite(node.body, scope)
            return result
        if isinstance(node, (ForInNode, MatchArmNode)):
            scope = dict(bindings)
            pattern = node.pattern
            if isinstance(pattern, str):
                scope.pop(pattern, None)
            elif isinstance(pattern, ASTNode):
                for binding in pattern.walk():
                    if isinstance(binding, IdentifierPatternNode):
                        scope.pop(binding.name, None)
            elif bindings:
                raise ReferenceAliasError("binding-pattern-unsupported", node)
            result = copy(node)
            if isinstance(node, ForInNode):
                result.iterable = self.rewrite(node.iterable, bindings)
            else:
                result.guard = self.rewrite(node.guard, scope)
            result.body = self.rewrite(node.body, scope)
            return result
        if bindings and isinstance(node, (LambdaNode, FunctionNode)):
            raise ReferenceAliasError("nested-callable-capture-unsupported", node)
        if isinstance(node, (VariableNode, ConstantNode)):
            bindings.pop(node.name, None)
        result = self.children(node, lambda child: self.rewrite(child, bindings))
        return self.call(result) if isinstance(result, FunctionCallNode) else result

    def shared_arguments(self, node):
        name = getattr(node.function, "name", node.function)
        function = self.candidates.get(name) if isinstance(name, str) else None
        if function is None or len(function.parameters) != len(node.arguments):
            return None
        parameters = function.parameters
        groups = {}
        for index, (parameter, argument) in enumerate(zip(parameters, node.arguments)):
            if _reference(parameter) and _location(argument):
                groups.setdefault(structural_key(argument), []).append(index)
        aliases = [
            indices
            for indices in groups.values()
            if len(indices) > 1 and any(_writable(parameters[i]) for i in indices)
        ]
        return (function, aliases) if aliases else None

    def call(self, node):
        match = self.shared_arguments(node)
        if match is None:
            return node
        if not all(_pure(argument) for argument in node.arguments):
            raise ReferenceAliasError("argument-evaluation-unsupported", node)
        return self.specialize(node, *match)

    def specialize(self, node, function, aliases):
        parameters = function.parameters
        if function.body is None:
            raise ReferenceAliasError("callee-body-unavailable", node)
        representatives = list(range(len(parameters)))
        for indices in aliases:
            types = [
                (
                    parameter.param_type.referenced_type
                    if isinstance(parameter.param_type, ReferenceType)
                    else parameter.param_type
                )
                for parameter in (parameters[i] for i in indices)
            ]
            if any(
                structural_key(value) != structural_key(types[0]) for value in types[1:]
            ):
                raise ReferenceAliasError("reference-view-types-differ", node)
            representative = next(i for i in indices if _writable(parameters[i]))
            for index in indices:
                representatives[index] = representative
        identity = (id(function), tuple(representatives))
        selected = self.specializations.get(identity)
        if selected is None:
            selected = deepcopy(function)
            selected.name = self.fresh(f"{function.name}_shared_references")
            kept = [
                i
                for i, representative in enumerate(representatives)
                if i == representative
            ]
            names = {i: self.fresh(f"crosstl_reference_{i}") for i in kept}
            bindings = {
                parameter.name: names[representatives[i]]
                for i, parameter in enumerate(parameters)
            }
            selected.parameters = [selected.parameters[i] for i in kept]
            for index, parameter in zip(kept, selected.parameters):
                parameter.name = names[index]
            # Cache before walking nested calls so recursive source graphs terminate.
            self.specializations[identity] = selected
            self.created.append(selected)
            selected.body = self.rewrite(selected.body, bindings)
        result = copy(node)
        result.function = IdentifierNode(selected.name)
        result.name = result.function
        result.arguments = [
            argument
            for i, argument in enumerate(node.arguments)
            if representatives[i] == i
        ]
        result.args = result.arguments
        return result

    def run(self):
        if not self.shared_calls:
            return self.ast
        self.names = {
            name
            for node in self.ast.walk()
            if isinstance(name := getattr(node, "name", None), str)
        }
        for functions in self.functions.values():
            for function in functions:
                # Outside a specialization there are no parameter bindings to
                # change. Only a call with shared arguments needs a new body.
                # Specializations still rewrite every use of their parameters.
                body = function.body
                if isinstance(body, ASTNode) and any(
                    isinstance(node, FunctionCallNode) and node in self.shared_calls
                    for node in body.walk()
                ):
                    function.body = self.rewrite(body, {})
        self.ast.functions.extend(self.created)
        return self.ast


def lower_reference_aliases(ast, copy=True):
    """Specialize identical references without mutating the caller's source AST.

    With ``copy=False`` the caller owns ``ast`` and nothing else reads it, so it is rewritten in place.
    """
    if not isinstance(ast, ASTNode):
        return ast
    return _Lowering(deepcopy(ast) if copy else ast).run()


def lower_rust_reference_aliases(ast):
    """Give a repeated location one mutable borrow and one write back.

    Rust normally reads the caller's tree directly. Avoid walking or copying
    function bodies when no signature can share a writable reference.
    """
    from .generic_pointer_spaces import program_function_nodes

    if any(_can_share_references(f) for f in program_function_nodes(ast)):
        return lower_reference_aliases(ast)
    return ast
