"""Discard zero-trip helper loops before checking private pointer accesses."""

from collections import Counter, defaultdict

from .ast import (
    BinaryOpNode,
    BlockNode,
    ConstantNode,
    ForNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    LiteralNode,
    ParameterNode,
    PrimitiveType,
    ShaderNode,
    TernaryOpNode,
    VariableNode,
)


def _int_type(kind):
    return (
        isinstance(kind, PrimitiveType)
        and kind.name == "int"
        and kind.size_bits in (None, 32)
    )


def _zero(value):
    return (
        isinstance(value, LiteralNode)
        and type(value.value) is int
        and value.value == 0
        and _int_type(value.literal_type)
    )


def _plain(node):
    return not (node.qualifiers or node.attributes or node.resource_qualifiers)


def _bound_parameter(function):
    """Match a trailing for (int i = 0; i < count; ...) using a value parameter."""
    if (
        not isinstance(function, FunctionNode)
        or function.generic_params
        or function.attributes
        or function.qualifiers
        or not isinstance(function.return_type, PrimitiveType)
        or function.return_type.name != "void"
        or not isinstance(function.body, BlockNode)
        or not function.body.statements
    ):
        return None
    statements = function.body.statements
    loop = statements[-1]
    if not isinstance(loop, ForNode):
        return None
    init, test = loop.init, loop.condition
    if not (
        isinstance(init, VariableNode)
        and _plain(init)
        and _int_type(init.var_type)
        and _zero(init.initial_value)
        and isinstance(test, BinaryOpNode)
        and test.operator == "<"
        and isinstance(test.left, IdentifierNode)
        and test.left.name == init.name
        and isinstance(test.right, IdentifierNode)
        and test.right.name != init.name
    ):
        return None
    name = test.right.name
    matches = [
        index for index, param in enumerate(function.parameters) if param.name == name
    ]
    if len(matches) != 1:
        return None
    index = matches[0]
    param = function.parameters[index]
    if not (
        isinstance(param, ParameterNode)
        and _plain(param)
        and _int_type(param.param_type)
        and not param.is_mutable
        and param.default_value is None
    ):
        return None
    # A prior reference could have written the parameter or taken its address.
    for stmt in statements[:-1]:
        if not isinstance(stmt, VariableNode) or any(
            getattr(node, "name", None) == name for node in stmt.walk()
        ):
            return None
    return index


def _passes_zero(call, index, arity, zeros):
    if call.generic_suffix_present or len(call.arguments) != arity:
        return False
    value = call.arguments[index]
    if isinstance(value, TernaryOpNode):
        test = value.condition
        if not isinstance(test, LiteralNode) or type(test.value) is not bool:
            return False
        value = value.true_expr if test.value else value.false_expr
    return isinstance(value, IdentifierNode) and value.name in zeros


def fold_frozen_loop_bounds(ast, constants, entry_point):
    """Specialize only closed shader entries with unambiguous direct calls.

    Keep each call, argument evaluation and helper preamble. A frozen zero
    must agree with the materialized declaration, and every caller must pass
    one. Any overload, shadow or use as a function value defeats the proof.
    """
    zeros = {
        item["name"]
        for item in constants
        if item["dtype"] == "int32" and item["value"] == 0
    }
    if not zeros or not isinstance(ast, ShaderNode) or not entry_point:
        return
    entries = {
        stage.entry_point.name for stage in ast.stages.values() if stage.entry_point
    }
    if entry_point not in entries:
        return
    zeros.intersection_update(
        decl.name
        for decl in ast.constants
        if isinstance(decl, ConstantNode)
        and _int_type(decl.const_type)
        and _zero(decl.value)
    )
    if not zeros:
        return
    candidates = {}
    for function in ast.functions:
        index = _bound_parameter(function)
        if index is not None and function.name not in entries:
            candidates[function.name] = (function, index)
    if not candidates:
        return

    declarations = Counter()
    uses = Counter()
    calls = defaultdict(list)
    for node in ast.walk():
        name = getattr(node, "name", None)
        if isinstance(name, str) and (name in zeros or name in candidates):
            if isinstance(node, IdentifierNode):
                uses[name] += 1
            else:
                declarations[name] += 1
        if isinstance(node, FunctionCallNode) and isinstance(
            node.function, IdentifierNode
        ):
            name = node.function.name
            if name in candidates:
                calls[name].append(node)
    zeros = {name for name in zeros if declarations[name] == 1}
    for name, (function, index) in candidates.items():
        if (
            declarations[name] == 1
            and calls[name]
            and len(calls[name]) == uses[name]
            and all(
                _passes_zero(call, index, len(function.parameters), zeros)
                for call in calls[name]
            )
        ):
            function.body.statements.pop()
