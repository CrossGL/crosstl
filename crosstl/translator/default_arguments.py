"""Utilities for lowering defaulted function arguments in ASTs."""

from __future__ import annotations

import copy
import re

from .ast import IdentifierNode


def lower_default_arguments(ast):
    """Append explicit default values to calls that omit trailing arguments."""
    if ast is None:
        return ast

    functions_by_name = {}
    for function in _iter_functions(ast):
        if getattr(function, "template_parameters", None):
            # A default may name a template parameter that only the call binds; the importer adds overloads instead.
            continue
        functions_by_name.setdefault(function.name, []).append(function)

    for node in _walk_ast(ast):
        if _node_class_name(node) != "FunctionCallNode":
            continue
        function_name = _function_call_name(node)
        if not function_name:
            continue
        arguments = list(getattr(node, "arguments", getattr(node, "args", [])) or [])
        target = _default_argument_target(
            functions_by_name, function_name, len(arguments)
        )
        if target is None:
            continue
        target_function, generic_bindings = target
        parameters = _function_parameters(target_function)
        # The names in these are those of the place where the function is declared.
        node.defaulted = len(parameters) - len(arguments)
        for parameter in parameters[len(arguments) :]:
            default = _clone_default_value(_parameter_default_value(parameter))
            if generic_bindings:
                _substitute_generic_names(default, generic_bindings)
            arguments.append(default)
        if hasattr(node, "arguments"):
            node.arguments = arguments
        node.args = arguments

    return ast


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
    for function in getattr(ast, "functions", []) or []:
        if _node_class_name(function) == "FunctionNode":
            yield function
    for stage in getattr(ast, "stages", {}).values():
        # A CrossGL stage block keeps the helpers declared inside it in ``local_functions``.
        for attribute in ("functions", "local_functions"):
            for function in getattr(stage, attribute, []) or []:
                if _node_class_name(function) == "FunctionNode":
                    yield function


def _node_class_name(node):
    return node.__class__.__name__ if hasattr(node, "__class__") else ""


def _function_call_name(node):
    function = getattr(node, "function", getattr(node, "name", None))
    if isinstance(function, IdentifierNode):
        return function.name
    if isinstance(function, str):
        return function
    return None


def _explicit_generic_call(function_name):
    """``(definition name, explicit arguments)`` for ``scale<float>(x)``.

    The CrossGL parser keeps an identifier call's explicit generic arguments
    in the callee name, so the spelled name never matches a definition.
    Returns ``None`` when the name carries no well-formed ``<...>`` suffix.
    """
    text = str(function_name or "").strip()
    if "<" not in text or not text.endswith(">"):
        return None
    base, _, rest = text.partition("<")
    base = base.strip()
    if not base:
        return None
    depth = 0
    arguments = []
    start = 0
    inner = rest[:-1]
    for index, character in enumerate(inner):
        if character in "<([{":
            depth += 1
        elif character in ">)]}":
            depth -= 1
            if depth < 0:
                return None
        elif character == "," and depth == 0:
            arguments.append(inner[start:index].strip())
            start = index + 1
    if depth != 0:
        return None
    arguments.append(inner[start:].strip())
    if not all(arguments):
        return None
    return base, arguments


def _substitute_generic_names(value, bindings):
    """Name the explicit types in a cloned default: ``T(2.0)`` -> ``float(2.0)``.

    A default written against a generic parameter is cloned to the call site,
    outside the definition where that parameter is declared, so every name
    the bindings cover must be spelled with the explicit argument instead.
    """
    patterns = {
        name: re.compile(rf"\b{re.escape(name)}\b")
        for name, replacement in bindings.items()
        if name != replacement
    }
    if not patterns:
        return

    def substitute(text):
        for name, pattern in patterns.items():
            text = pattern.sub(bindings[name], text)
        return text

    stack = [value]
    seen = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            stack.extend(node.values())
            continue
        if isinstance(node, list):
            for index, item in enumerate(node):
                if isinstance(item, str):
                    node[index] = substitute(item)
                else:
                    stack.append(item)
            continue
        if isinstance(node, (tuple, set)) or not hasattr(node, "__dict__"):
            continue
        for field_name, field_value in vars(node).items():
            if field_name in {"annotations", "parent", "source_location"}:
                continue
            if field_name == "name" and isinstance(field_value, str):
                setattr(node, field_name, substitute(field_value))
            else:
                stack.append(field_value)


def _generic_parameter_count(function):
    return len(getattr(function, "generic_params", None) or [])


def _default_argument_target(functions_by_name, function_name, argument_count):
    explicit = _explicit_generic_call(function_name)
    explicit_arguments = []
    if explicit is None:
        functions = functions_by_name.get(function_name, [])
    else:
        base_name, explicit_arguments = explicit
        explicit_count = len(explicit_arguments)
        # An explicit generic call binds a generic definition whose leading
        # parameters the spelled arguments fill; a concrete overload of the
        # same name never supplies its defaults. Definitions whose generic
        # parameter count matches exactly win over ones reached only through
        # a defaulted generic parameter.
        functions = [
            function
            for function in functions_by_name.get(base_name, [])
            if _generic_parameter_count(function) >= explicit_count
        ]
        exact_generic = [
            function
            for function in functions
            if _generic_parameter_count(function) == explicit_count
        ]
        if exact_generic:
            functions = exact_generic

    if any(
        len(_function_parameters(function)) == argument_count for function in functions
    ):
        return None

    candidates = []
    for function in functions:
        parameters = _function_parameters(function)
        if argument_count >= len(parameters):
            continue
        omitted = parameters[argument_count:]
        if all(
            _parameter_default_value(parameter) is not None for parameter in omitted
        ):
            candidates.append(function)
    if len(candidates) != 1:
        return None
    function = candidates[0]
    generic_names = [
        getattr(parameter, "name", None)
        for parameter in getattr(function, "generic_params", None) or []
    ]
    bindings = {
        name: argument
        for name, argument in zip(generic_names, explicit_arguments)
        if name
    }
    return function, bindings


def _function_parameters(function):
    return list(getattr(function, "parameters", getattr(function, "params", [])) or [])


def _parameter_default_value(parameter):
    return getattr(parameter, "default_value", getattr(parameter, "value", None))
