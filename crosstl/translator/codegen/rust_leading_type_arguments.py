"""CrossGL's leading type arguments of a generic call, written as a Rust turbofish.

CrossGL can name the type parameters of a generic function with leading arguments: ``bump(vec2, w, w)`` calls
``void bump<T>(inout T value, T step)`` with ``T = vec2``.  Rust passes them as a turbofish,
``bump::<Vec2>(&mut w, w)``.  Before generation each such call takes the explicit form ``bump<vec2>(w, w)``, which
the Rust generator already writes as a turbofish (``rust_values.rust_turbofish_callable_name``), so the type is no
longer passed as a value.

A call is rewritten only when it is unambiguous: one program function has the name, the call passes exactly one
argument per type parameter and per value parameter, and each leading argument names a type rather than a value in
scope.  Any other call is left as written, and the generator checks it as usual.
"""

from ..ast import (
    EnumNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    ParameterNode,
    StructNode,
    VariableNode,
)
from ..semantics.builtin_type_names import BUILTIN_TYPE_NAMES
from ..semantics.rewrite import child_slots, get_child
from .generic_function_utils import generic_function_parameters


def _nodes(root):
    """Every node under ``root`` paired with the type parameters of its enclosing functions, without recursion."""
    stack = [(root, frozenset())]
    while stack:
        node, generic_scope = stack.pop()
        if isinstance(node, FunctionNode):
            generic_scope = generic_scope | frozenset(generic_function_parameters(node))
        yield node, generic_scope
        children = [get_child(node, field, key) for field, key in child_slots(node)]
        stack.extend((child, generic_scope) for child in reversed(children))


def _parameters(function):
    return list(
        getattr(function, "parameters", getattr(function, "params", None)) or []
    )


class _Program:
    def __init__(self, ast):
        self.functions = {}
        self.type_names = set(BUILTIN_TYPE_NAMES)
        self.value_names = set()
        self.calls = []
        for node, generic_scope in _nodes(ast):
            name = getattr(node, "name", None)
            if isinstance(node, FunctionNode):
                self.functions.setdefault(name, []).append(node)
            elif isinstance(node, (StructNode, EnumNode)) and isinstance(name, str):
                self.type_names.add(name)
            elif isinstance(node, (VariableNode, ParameterNode)) and isinstance(
                name, str
            ):
                self.value_names.add(name)
            elif isinstance(node, FunctionCallNode):
                self.calls.append((node, generic_scope))

    def type_argument(self, argument, generic_scope):
        """The CrossGL type ``argument`` names, or None when it is a value."""
        if not isinstance(argument, IdentifierNode) or not isinstance(
            argument.name, str
        ):
            return None
        name = argument.name
        if name in self.value_names:
            return None
        if name in generic_scope or name in self.type_names:
            return name
        return None

    def split(self, call, generic_scope):
        function = getattr(call, "function", None)
        if not isinstance(function, IdentifierNode) or not isinstance(
            function.name, str
        ):
            return None
        candidates = self.functions.get(function.name) or []
        if len(candidates) != 1:
            return None
        generic_params = generic_function_parameters(candidates[0])
        arguments = list(getattr(call, "arguments", None) or [])
        count = len(generic_params)
        if not count or len(arguments) != count + len(_parameters(candidates[0])):
            return None
        types = [
            self.type_argument(argument, generic_scope)
            for argument in arguments[:count]
        ]
        if any(type_name is None for type_name in types):
            return None
        return f"{function.name}<{', '.join(types)}>", arguments[count:]


def split_rust_leading_type_arguments(ast):
    """Rewrite each call ``f(T, x)`` of a generic program function ``f`` to the explicit form ``f<T>(x)``."""
    program = _Program(ast)
    for call, generic_scope in program.calls:
        split = program.split(call, generic_scope)
        if split is None:
            continue
        callee, arguments = split
        call.function = IdentifierNode(callee)
        call.name = call.function
        call.arguments = arguments
        call.args = arguments
    return ast
