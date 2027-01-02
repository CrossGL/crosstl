"""Utilities for lowering defaulted function arguments in ASTs.

A call that omits trailing arguments gets their default values. Where the types of the arguments choose between several
functions, ``size(S s, int n = 2)`` beside ``size(T t)``, the call stays as it is and the function gets an overload
without the omitted parameters, ``size(S s) { return size(s, 2); }``. The target then chooses as the source language
does, which looks at the types of the written arguments only (C++ [over.match.viable]).
"""

from __future__ import annotations

import copy

from ..backend import common_ast
from . import ast as A
from .ast import IdentifierNode

# Their trees name a variable by its text.
_TEXT_NAMES = frozenset({"cuda", "hip", "opencl"})


def lower_default_arguments(ast, language=None):
    """Append explicit default values to calls that omit trailing arguments.

    ``ast`` is a CrossGL program or, with its ``language``, the tree of a source file.
    """
    if ast is None:
        return ast

    functions_by_name, scopes = {}, {}
    defaulted_names = set()
    for scope, function in _iter_functions(ast):
        if getattr(function, "template_parameters", None):
            # A default may name a template parameter that only the call binds; the importer adds overloads instead.
            continue
        functions_by_name.setdefault(function.name, []).append(function)
        scopes[id(function)] = scope
        parameters = _function_parameters(function)
        if parameters and _parameter_default_value(parameters[-1]) is not None:
            defaulted_names.add(function.name)

    # An omitted suffix must include the last parameter. Keep every overload
    # of a matching name, including those that take the written arguments.
    if not defaulted_names:
        return ast

    chosen_by_types = {}
    for node in _walk_ast(ast):
        if _node_class_name(node) != "FunctionCallNode":
            continue
        function_name = _function_call_name(node)
        if not function_name or function_name not in defaulted_names:
            continue
        arguments = list(getattr(node, "arguments", getattr(node, "args", [])) or [])
        functions = functions_by_name[function_name]
        candidates = _default_argument_targets(functions, len(arguments))
        if not candidates:
            continue
        if len(candidates) > 1 or any(
            len(_function_parameters(function)) == len(arguments)
            for function in functions
        ):
            for function in candidates:
                chosen_by_types[id(function), len(arguments)] = function
            continue
        if language == "hip":
            # Its importer writes the default values of the parameters, and the CrossGL program fills the call.
            continue
        parameters = _function_parameters(candidates[0])
        # The names in these are those of the place where the function is declared.
        node.defaulted = len(parameters) - len(arguments)
        for parameter in parameters[len(arguments) :]:
            arguments.append(_clone_default_value(_parameter_default_value(parameter)))
        if hasattr(node, "arguments"):
            node.arguments = arguments
        node.args = arguments

    for (_function, count), function in chosen_by_types.items():
        overload = _shorter_overload(function, count, language)
        taken = map(_parameter_types, functions_by_name[function.name])
        if _parameter_types(overload) not in taken:
            functions_by_name[function.name].append(overload)
            scope = scopes[id(function)]
            scope.insert(scope.index(function) + 1, overload)
    return ast


def _shorter_overload(function, count, language):
    """An overload of ``function`` with its first ``count`` parameters, which gives the others their default values."""
    parameters = _function_parameters(function)
    values = [
        _clone_default_value(_parameter_default_value(parameter))
        for parameter in parameters[count:]
    ]
    body, function.body = function.body, None
    try:
        overload = copy.deepcopy(function)
    finally:
        function.body = body
    _clear_parent_links(overload)
    kept = _function_parameters(overload)[:count]
    if isinstance(function, A.FunctionNode):
        overload.parameters = overload.params = kept
        names = [IdentifierNode(parameter.name) for parameter in kept]
        call = A.FunctionCallNode(IdentifierNode(function.name), names + values)
        result = getattr(function.return_type, "name", "")
        statement = (
            A.ExpressionStatementNode(call) if result == "void" else A.ReturnNode(call)
        )
        overload.body = A.BlockNode([statement])
        return overload
    overload.params = kept
    names = [
        parameter["name"] if isinstance(parameter, dict) else parameter.name
        for parameter in kept
    ]
    if language not in _TEXT_NAMES:
        names = [common_ast.VariableNode("", name) for name in names]
    call = common_ast.FunctionCallNode(function.name, names + values)
    is_void = str(function.return_type) == "void"
    overload.body = [call if is_void else common_ast.ReturnNode(call)]
    return overload


def _parameter_types(function):
    return [
        str(
            parameter.get("type")
            if isinstance(parameter, dict)
            else getattr(parameter, "param_type", None)
            or getattr(parameter, "vtype", "")
        )
        for parameter in _function_parameters(function)
    ]


def _clone_default_value(value):
    clone = copy.deepcopy(value)
    _clear_parent_links(clone)
    return clone


def _clear_parent_links(value):
    stack = [value]
    seen = set()
    while stack:
        node = stack.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen.add(node_id)

        if hasattr(node, "parent"):
            node.parent = None

        child_nodes = getattr(node, "child_nodes", None)
        if callable(child_nodes):
            stack.extend(child_nodes())
            continue

        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple, set)):
            stack.extend(node)


def _walk_ast(root):
    walk = getattr(root, "walk", None)
    if callable(walk):
        yield from walk()
        return

    stack = [root]
    seen = set()
    while stack:
        value = stack.pop()
        value_id = id(value)
        if value_id in seen:
            continue
        seen.add(value_id)

        if isinstance(value, dict):
            stack.extend(value.values())
            continue
        if isinstance(value, (list, tuple, set)):
            stack.extend(value)
            continue
        if not hasattr(value, "__dict__"):
            continue

        yield value
        for field_name, field_value in vars(value).items():
            if field_name in {"annotations", "parent", "source_location"}:
                continue
            stack.append(field_value)


def _iter_functions(ast):
    """Each function of ``ast`` with the list that holds it."""
    # The HIP parser keeps the declarations of a file in one list.
    scopes = [getattr(ast, "functions", None) or getattr(ast, "statements", None)]
    for stage in getattr(ast, "stages", {}).values():
        # A CrossGL stage block keeps the helpers declared inside it in ``local_functions``.
        scopes += [
            getattr(stage, attribute, None)
            for attribute in ("functions", "local_functions")
        ]
    for scope in scopes:
        for function in scope or []:
            if _node_class_name(function) == "FunctionNode":
                yield scope, function


def _node_class_name(node):
    return node.__class__.__name__ if hasattr(node, "__class__") else ""


def _function_call_name(node):
    function = getattr(node, "function", getattr(node, "name", None))
    if isinstance(function, IdentifierNode):
        return function.name
    if isinstance(function, str):
        return function
    return None


def _default_argument_targets(functions, argument_count):
    """The functions whose parameters behind the first ``argument_count`` all have default values."""
    candidates = []
    for function in functions:
        omitted = _function_parameters(function)[argument_count:]
        if omitted and all(
            _parameter_default_value(parameter) is not None for parameter in omitted
        ):
            candidates.append(function)
    return candidates


def _function_parameters(function):
    return list(getattr(function, "parameters", getattr(function, "params", [])) or [])


def _parameter_default_value(parameter):
    if isinstance(parameter, dict):
        value = parameter.get("default")
    else:
        value = getattr(parameter, "default_value", getattr(parameter, "value", None))
    # The CUDA and HIP importers refuse a default value that their parsers could not read.
    return None if _node_class_name(value) == "UnparsedParameterDefault" else value
