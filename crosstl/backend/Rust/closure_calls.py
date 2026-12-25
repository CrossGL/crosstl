"""Calls of a local Rust closure, ``let g = |x: f32| x * k; g(a) + g(b)``, as blocks at the calls.

CrossGL has no closure values. A closure that its function only calls is replaced by its body: ``g(a)`` becomes
``{ let x: f32 = a; x * k }``. A closure borrows what it captures, so nothing changes that before the call, and
a closure that changes a variable changes the variable itself (Rust Reference, "Closure types"). A ``return`` in the
body leaves the closure alone, as ``break`` does with a labeled block.

A closure that is passed on, one that owns a copy of something (``move``) that its function changes, and one whose
captured names mean something else at the call keep their form.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import ASTNode, FunctionCallNode, MemberAccessNode, MethodCallNode
from .RustAst import (
    AssignmentNode,
    BlockNode,
    BreakNode,
    ClosureNode,
    FunctionNode,
    LabeledBlockNode,
    LetNode,
    MatchStructPatternNode,
    ReturnNode,
    StructInitializationNode,
    TryNode,
)

_NAME = re.compile(r"(?!true$|false$)[A-Za-z_]\w*")

__all__ = ["bound_names", "function_bodies", "inline_closure_calls", "nodes_below"]


def inline_closure_calls(program):
    """Replace the calls of local closures in the functions of ``program`` by what the closures compute."""
    counter = [0]
    for function in function_bodies(program):
        for closure in _local_closures(function.body):
            _inline(function, closure, counter)


def function_bodies(program):
    """The functions of ``program`` that have a body, the methods included."""
    functions = list(program.functions)
    for block in program.impl_blocks:
        functions += block.functions
    return [function for function in functions if getattr(function, "body", None)]


def nodes_below(value):
    """The nodes below ``value``; one that two fields hold, as an ``if`` holds its first branch, comes once."""
    pending, seen = [value], set()
    while pending:
        value = pending.pop()
        if isinstance(value, (list, tuple)):
            pending.extend(reversed(value))
        elif isinstance(value, ASTNode) and id(value) not in seen:
            seen.add(id(value))
            yield value
            pending.extend(reversed(_children(value)))


def _children(node):
    """The values of the fields of ``node``, without the second name that a block has for its value."""
    return [
        value
        for field, value in vars(node).items()
        if not (isinstance(node, BlockNode) and field == "returns_value")
    ]


def _local_closures(body):
    return [
        node
        for node in nodes_below(body)
        if isinstance(node, LetNode)
        and isinstance(node.name, str)
        and isinstance(node.value, ClosureNode)
        and not node.value.is_async
        and not any(
            isinstance(inner, TryNode) for inner in nodes_below(node.value.body)
        )
    ]


def _names(value):
    """The words that ``value`` uses as names of variables, once for each use."""
    found, pending, seen = [], [value], set()
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            pending.extend(reversed(value))
        elif isinstance(value, ASTNode) and id(value) not in seen:
            seen.add(id(value))
            if isinstance(value, MemberAccessNode):
                pending.append(value.object)
            elif isinstance(value, MethodCallNode):
                pending += [value.args, value.object]
            elif isinstance(value, (StructInitializationNode, MatchStructPatternNode)):
                pending += [item for _field, item in reversed(value.fields)]
            else:
                pending.extend(reversed(_children(value)))
    return found


def bound_names(value):
    """The names that the statements and patterns in ``value`` declare, once for each declaration."""
    bound = []
    for node in nodes_below(value):
        if isinstance(node, ClosureNode):
            for parameter in node.params:
                bound += _names(parameter.pattern)
        elif isinstance(node, LetNode):
            bound += _names(node.name)
        else:
            for field in ("pattern", "variable", "iterator"):
                bound += _names(getattr(node, field, None))
    return bound


def _written_names(value):
    return {
        name
        for node in nodes_below(value)
        if isinstance(node, AssignmentNode)
        for name in _names(node.left)[:1]
    }


def _scope(body, let):
    """The statements behind ``let`` in its block, which are the ones that see its name."""
    for owner in (None, *nodes_below(body)):
        lists = [body] if owner is None else _children(owner)
        for items in lists:
            if isinstance(items, list) and any(item is let for item in items):
                index = next(i for i, item in enumerate(items) if item is let)
                last = [owner.expression] if isinstance(owner, BlockNode) else []
                return [*items[index + 1 :], *last]
    return []


def _inline(function, let, counter):
    name, closure = let.name, let.value
    body = function.body
    scope = _scope(body, let)
    calls = [
        node
        for node in nodes_below(scope)
        if isinstance(node, FunctionCallNode) and node.name == name
    ]
    parameters = [parameter.name for parameter in function.params or []]
    bound = parameters + bound_names(body)
    if (
        not calls
        or bound.count(name) != 1
        # Its calls are all that names it.
        or _names(scope).count(name) != len(calls)
        or any(len(call.args) != len(closure.params) for call in calls)
    ):
        return
    own = set(bound_names(closure))
    captured = {word for word in _names(closure.body) if word in bound} - own
    if any(bound.count(word) > 1 for word in captured):
        return
    if closure.is_move and captured & _written_names(body):
        return

    made, called = {}, {id(call) for call in calls}

    def replaced(value):
        if id(value) in made:
            return made[id(value)]
        if isinstance(value, list):
            value[:] = [replaced(item) for item in value if item is not let]
        elif isinstance(value, tuple):
            return tuple(replaced(item) for item in value)
        elif isinstance(value, ASTNode):
            made[id(value)] = value
            for field, item in list(vars(value).items()):
                if isinstance(item, (list, tuple, ASTNode)):
                    setattr(value, field, replaced(item))
            if id(value) in called:
                made[id(value)] = _body_with(closure, value.args, counter)
                return made[id(value)]
        return value

    replaced(body)


def _body_with(closure, arguments, counter):
    """A block with the value of ``closure`` for ``arguments``."""
    closure = copy.deepcopy(closure)
    statements = []
    # A parameter that stays what it is stands for the caller's variable itself, which may be a texture.
    fixed = set(bound_names(closure.body)) | _written_names(closure.body)
    same = {
        parameter.pattern: str(argument)
        for argument, parameter in zip(arguments, closure.params)
        if isinstance(parameter.pattern, str)
        and isinstance(argument, str)
        and _NAME.fullmatch(argument)
        and not {argument, parameter.pattern} & fixed
        and all(
            other is parameter or argument not in _names(other.pattern)
            for other in closure.params
        )
    }
    if same:
        closure.body = _substituted(closure.body, same)
        kept = [
            (argument, parameter)
            for argument, parameter in zip(arguments, closure.params)
            if parameter.pattern not in list(same)
        ]
        arguments = [argument for argument, _parameter in kept]
        closure.params = [parameter for _argument, parameter in kept]
    names = list(arguments)
    if len(arguments) > 1:
        # Each argument is computed before the first parameter hides a variable of the caller.
        names = []
        for argument, parameter in zip(arguments, closure.params):
            counter[0] += 1
            names.append(f"cgl_argument_{counter[0]}")
            statements.append(_let(names[-1], argument, parameter.param_type))
    for value, parameter in zip(names, closure.params):
        if parameter.pattern != "_":
            statements.append(_let(parameter.pattern, value, parameter.param_type))
    result = closure.body
    if isinstance(result, BlockNode) and not _returns(result):
        statements += result.statements
        result = result.expression
    elif isinstance(result, AssignmentNode):
        statements.append(result)
        result = None
    elif _returns(result):
        counter[0] += 1
        label = f"'cgl_closure_{counter[0]}"
        if not isinstance(result, BlockNode):
            result = BlockNode([], result)
        result = LabeledBlockNode(label, _with_breaks(result, label))
        if closure.return_type:
            statements.append(_let(label[1:], result, closure.return_type))
            result = label[1:]
    if not statements and result is not None:
        return result
    return BlockNode(statements, result)


def _substituted(value, names):
    """``value`` with the variables ``names`` maps under their new names."""
    if isinstance(value, str):
        return names[value] if value in names else value
    if isinstance(value, (list, tuple)):
        return type(value)(_substituted(item, names) for item in value)
    if not isinstance(value, ASTNode):
        return value
    if isinstance(value, StructInitializationNode):
        value.fields = [
            (field, _substituted(item, names)) for field, item in value.fields
        ]
        return value
    kept = {MemberAccessNode: "member", MethodCallNode: "method"}.get(type(value))
    for field, item in list(vars(value).items()):
        if field != kept and (field != "name" or not isinstance(item, str)):
            setattr(value, field, _substituted(item, names))
    return value


def _let(pattern, value, type_name):
    return LetNode(pattern, value, type_name)


def _returns(value):
    if isinstance(value, (list, tuple)):
        return any(map(_returns, value))
    if isinstance(value, ReturnNode):
        return True
    if not isinstance(value, ASTNode) or isinstance(value, (ClosureNode, FunctionNode)):
        return False
    return any(map(_returns, _children(value)))


def _with_breaks(value, label):
    """``value`` with each ``return`` of the closure as a ``break`` out of the block ``label``."""
    if isinstance(value, ReturnNode):
        return BreakNode(label, value.value)
    if isinstance(value, list):
        value[:] = [_with_breaks(item, label) for item in value]
    elif isinstance(value, tuple):
        return tuple(_with_breaks(item, label) for item in value)
    elif isinstance(value, ASTNode) and not isinstance(
        value, (ClosureNode, FunctionNode)
    ):
        for field, item in list(vars(value).items()):
            if isinstance(item, (list, tuple, ASTNode)):
                setattr(value, field, _with_breaks(item, label))
    return value
