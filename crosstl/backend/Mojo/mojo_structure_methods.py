"""The methods of Mojo structures as CrossGL functions.

CrossGL structures hold data only, so ``def area(self, scale: Float32) -> Float32`` of ``struct Box`` becomes the
function ``float Box_area(Box self_value, float scale)``, and ``box.area(2.0)`` calls it. ``mut self`` is an
``inout`` parameter, a ``@staticmethod`` takes no receiver, and ``__init__(out self, ...)`` returns the structure it
fills. ``a + b``, ``-a``, ``a == b`` and ``a[i]`` call the methods Mojo gives those operators (``__add__``,
``__neg__``, ``__eq__``, ``__getitem__``). The importer finds the structure from the type of the receiver.
"""

from __future__ import annotations

import copy

from ..common_ast import BinaryOpNode, FunctionNode, VariableNode

__all__ = [
    "collect_methods",
    "constructed_structure",
    "item_assignment",
    "lower_structure_methods",
    "method_call",
    "method_names_used",
    "operator_assignment",
    "operator_call",
    "operator_type",
    "positional_arguments",
]

_BINARY = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "truediv",
    "//": "floordiv",
    "%": "mod",
    "**": "pow",
    "@": "matmul",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "lshift",
    ">>": "rshift",
}
_COMPARED = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
_UNARY = {"-": "__neg__", "+": "__pos__", "~": "__invert__"}
# What Mojo runs when it copies, moves or destroys a value; a CrossGL value is copied as it is.
_LIFETIME = {"__copyinit__", "__moveinit__", "__del__"}


def _kind(node) -> str:
    return type(node).__name__


def _is_static(method) -> bool:
    return any(
        getattr(attribute, "name", attribute) == "staticmethod"
        for attribute in method.attributes or []
    )


def _is_lifetime(method) -> bool:
    if method.name in _LIFETIME:
        return True
    names = [parameter.name for parameter in method.params or []]
    return method.name == "__init__" and names[-1:] in (["copy"], ["take"], ["move"])


def lower_structure_methods(program):
    """Move the methods of ``program``'s structures into functions that take the receiver as a parameter."""
    functions = getattr(program, "functions", None) or []
    taken = {
        node.name
        for node in functions
        if _kind(node) in {"FunctionNode", "StructNode"} and isinstance(node.name, str)
    }
    lowered = []
    for node in functions:
        lowered.append(node)
        if _kind(node) != "StructNode" or not getattr(node, "methods", None):
            continue
        names = {}
        for method in node.methods:
            if _is_lifetime(method):
                node.has_lifetime_methods = True
                continue
            if method.name not in names:
                name = f"{node.name}_{method.name.strip('_')}"
                while name in taken:
                    name += "_"
                names[method.name] = name
                taken.add(name)
            lowered.append(_function(node.name, method, names[method.name]))
        node.methods = []
    if getattr(program, "functions", None):
        program.functions = lowered


def _function(structure, method, name):
    """``method`` of ``structure`` as the function ``name``."""
    function = copy.copy(method)
    function.name = name
    function.method_of = (structure, method.name)
    function.takes_receiver = False
    if _is_static(method) or not method.params:
        function.attributes = [
            attribute
            for attribute in method.attributes or []
            if getattr(attribute, "name", attribute) != "staticmethod"
        ]
        return function
    receiver, *rest = method.params
    own = copy.copy(receiver)
    own.name = _unused_name(method)
    own.vtype = structure
    function.params = [own, *rest]
    function.body = _renamed(copy.deepcopy(method.body), receiver.name, own.name)
    if method.name == "__init__":
        # A parameter ``out x: T`` with that name is the function's result.
        own.parameter_convention = "out"
        function.return_type = None
        return function
    convention = str(getattr(receiver, "parameter_convention", None) or "")
    function.takes_receiver = True
    own.is_written_receiver = convention.split("[")[0] in {"mut", "inout"}
    own.parameter_convention = None
    return function


def _nodes(root):
    pending = [root]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
        elif hasattr(node, "__dict__"):
            yield node
            pending.extend(
                value for key, value in vars(node).items() if key != "parent"
            )


def _unused_name(method):
    names = {
        node.name
        for node in _nodes([method.params, method.body])
        if isinstance(getattr(node, "name", None), str)
    }
    name = "self_value"
    while name in names:
        name += "_"
    return name


def _renamed(body, old, new):
    for node in _nodes(body):
        if isinstance(node, VariableNode) and node.name == old:
            node.name = new
    return body


def collect_methods(program) -> dict[str, dict[str, list[FunctionNode]]]:
    """The functions that ``lower_structure_methods`` made, by structure and method name."""
    methods = {}
    for node in getattr(program, "functions", None) or []:
        owner = getattr(node, "method_of", None)
        if owner:
            methods.setdefault(owner[0], {}).setdefault(owner[1], []).append(node)
    return methods


def method_names_used(generator, node):
    """The functions of structures' methods that the expression ``node`` may call, whatever its receiver's type."""
    kind, names = _kind(node), ()
    if kind == "AssignmentNode" and _kind(node.left) == "ArrayAccessNode":
        operation = _BINARY.get(node.operator[:-1])
        names = ("__setitem__", f"__i{operation}__", f"__{operation}__")
    elif kind == "MethodCallNode":
        names = (node.method,)
    elif kind == "FunctionCallNode":
        own = generator.structure_methods.get(node.name, {}).get("__init__", ())
        return {function.name for function in own}
    elif kind == "BinaryOpNode" and node.op in _BINARY:
        names = (f"__{_BINARY[node.op]}__", f"__r{_BINARY[node.op]}__")
    elif kind == "BinaryOpNode" and node.op in _COMPARED:
        names = (f"__{_COMPARED[node.op]}__", "__eq__")
    elif kind == "UnaryOpNode" and node.op in _UNARY:
        names = (_UNARY[node.op],)
    elif kind == "ArrayAccessNode":
        names = ("__getitem__",)
    elif kind == "AssignmentNode" and node.operator[:-1] in _BINARY:
        operation = _BINARY[node.operator[:-1]]
        names = (f"__i{operation}__", f"__{operation}__")
    return {
        function.name
        for methods in generator.structure_methods.values()
        for name in names
        for function in methods.get(name, ())
    }


def _chosen(functions, count):
    """The one of the overloads ``functions`` that takes ``count`` arguments besides its receiver, else ``None``."""
    fitting = []
    for function in functions or ():
        parameters = [
            parameter
            for parameter in function.params or []
            if getattr(parameter, "parameter_convention", None) != "out"
        ][1 if function.takes_receiver else 0 :]
        required = [
            parameter
            for parameter in parameters
            if getattr(parameter, "default_value", None) is None
        ]
        if len(required) <= count <= len(parameters):
            fitting.append(function)
    return fitting[0] if fitting else None


def _found(generator, node):
    """``(function, receivers)`` of the method call ``node``, or ``None`` when no structure has such a method."""
    receiver = node.object
    count = len(node.args or [])
    if (
        _kind(receiver) == "VariableNode"
        and receiver.name in generator.structure_methods
        and not generator.is_scoped_value_name(receiver.name)
    ):
        own = generator.structure_methods[receiver.name].get(node.method)
        static = [function for function in own or () if not function.takes_receiver]
        function = _chosen(static, count)
        return (function, []) if function else None
    own = generator.structure_methods.get(generator.expression_type(receiver))
    function = _chosen((own or {}).get(node.method), count)
    if function is None:
        return None
    return function, [receiver] if function.takes_receiver else []


def positional_arguments(names, arguments):
    """``arguments`` in the order of the parameter ``names``; ``None`` when a keyword leaves a gap or fits none."""
    ordered, keywords = [], {}
    for argument in arguments or []:
        if (
            _kind(argument) == "AssignmentNode"
            and argument.operator == "="
            and _kind(argument.left) == "VariableNode"
        ):
            keywords[argument.left.name] = argument.right
        elif keywords:
            return None
        else:
            ordered.append(argument)
    for name in names[len(ordered) :]:
        if not keywords:
            break
        if name not in keywords:
            return None
        ordered.append(keywords.pop(name))
    return None if keywords else ordered


def _call_text(generator, function, receivers, arguments):
    names = [
        parameter.name
        for parameter in function.params or []
        if getattr(parameter, "parameter_convention", None) != "out"
    ][len(receivers) :]
    ordered = positional_arguments(names, arguments)
    if ordered is None:
        return generator.refuse_import(
            f"the call of the Mojo method '{'.'.join(function.method_of)}' names its arguments in an order "
            "the importer cannot write",
            placeholder="0",
        )
    texts = ", ".join(map(generator.generate_expression, [*receivers, *ordered]))
    return f"{generator.map_identifier_name(function.name)}({texts})"


def _result_type(generator, function):
    if function.method_of[1] == "__init__":
        return function.method_of[0]
    return (
        generator.value_type_of(function.return_type) if function.return_type else None
    )


def method_call(generator, node):
    """``(CrossGL text, type)`` of the call ``node`` of a structure's own method, else ``None``."""
    found = _found(generator, node)
    if found is None:
        return None
    function, receivers = found
    return (
        lambda: _call_text(generator, function, receivers, node.args),
        _result_type(generator, function),
    )


def constructed_structure(generator, node):
    """``(CrossGL text, type)`` of ``Box(...)`` where ``Box`` is a structure of the program, else ``None``."""
    members = generator.structure_members.get(node.name)
    if members is None:
        return None
    arguments = node.args or []
    initializers = generator.structure_methods.get(node.name, {}).get("__init__")
    function = _chosen(initializers, len(arguments))
    if function is not None:
        return lambda: _call_text(generator, function, [], arguments), node.name
    ordered = positional_arguments(list(members), arguments)
    if ordered is None:
        return None
    return (
        lambda: f"{generator.map_identifier_name(node.name)}"
        f"({', '.join(map(generator.generate_expression, ordered))})",
        node.name,
    )


def _indices(node):
    """The arguments that ``a[i]`` or ``a[i, j]`` gives ``__getitem__``."""
    return (
        list(node.index.elements) if _kind(node.index) == "TupleNode" else [node.index]
    )


def item_assignment(generator, node):
    """The CrossGL call of ``__setitem__`` that ``a[i, j] = b`` or ``a[i] += b`` of a structure is, else ``None``."""
    place = node.left
    if _kind(place) != "ArrayAccessNode" or not generator.structure_methods:
        return None
    own = generator.structure_methods.get(generator.expression_type(place.array), {})
    indices, value = _indices(place), node.right
    function = _chosen(own.get("__setitem__"), len(indices) + 1)
    if function is None:
        return None
    if node.operator != "=":
        if any(
            _kind(item) in ("FunctionCallNode", "MethodCallNode")
            for index in indices
            for item in _nodes(index)
        ):
            return generator.refuse_import(
                "an operator that assigns to an item of a structure whose index calls a function, which the "
                "importer would call twice",
                placeholder="0",
            )
        value = BinaryOpNode(place, node.operator[:-1], value)
    return _call_text(generator, function, [place.array], [*indices, value])


def _operator(generator, node):
    """``(function, operands, negated)`` of the operator ``node`` of a structure, else ``None``."""
    methods = generator.structure_methods
    if not methods:
        return None

    def method(operand, name, count):
        own = methods.get(generator.expression_type(operand), {})
        return _chosen(own.get(name), count)

    kind = _kind(node)
    if kind == "UnaryOpNode" and node.op in _UNARY:
        function = method(node.operand, _UNARY[node.op], 0)
        return function and (function, [node.operand], False)
    if kind == "ArrayAccessNode":
        indices = _indices(node)
        function = method(node.array, "__getitem__", len(indices))
        return function and (function, [node.array, *indices], False)
    if kind != "BinaryOpNode":
        return None
    if node.op in _BINARY:
        name = _BINARY[node.op]
        function = method(node.left, f"__{name}__", 1)
        if function:
            return function, [node.left, node.right], False
        function = method(node.right, f"__r{name}__", 1)
        if function:
            return function, [node.right, node.left], False
        return None
    if node.op in _COMPARED:
        function = method(node.left, f"__{_COMPARED[node.op]}__", 1)
        if function:
            return function, [node.left, node.right], False
        if node.op == "!=":
            function = method(node.left, "__eq__", 1)
            return function and (function, [node.left, node.right], True)
    return None


def operator_call(generator, node):
    """The CrossGL call of the method that the operator ``node`` of a structure stands for, else ``None``."""
    found = _operator(generator, node)
    if not found:
        return None
    function, operands, negated = found
    text = _call_text(generator, function, operands[:1], operands[1:])
    return f"(!{text})" if negated else text


def operator_type(generator, node):
    """The CrossGL type of the operator ``node`` of a structure, else ``None``."""
    found = _operator(generator, node)
    return _result_type(generator, found[0]) if found else None


def operator_assignment(generator, node):
    """The CrossGL statement of ``a += b`` for a structure ``a`` that defines the operator, else ``None``."""
    name = _BINARY.get(node.operator[:-1]) if node.operator.endswith("=") else None
    if name is None or not generator.structure_methods:
        return None
    own = generator.structure_methods.get(generator.expression_type(node.left), {})
    in_place = _chosen(own.get(f"__i{name}__"), 1)
    if in_place:
        return _call_text(generator, in_place, [node.left], [node.right])
    function = _chosen(own.get(f"__{name}__"), 1)
    if function is None:
        return None
    text = _call_text(generator, function, [node.left], [node.right])
    return f"{generator.generate_expression(node.left)} = {text}"
