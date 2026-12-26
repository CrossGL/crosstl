"""Mojo functions with compile-time parameters that are values, written once for the values of each call.

::

    fn scale[n: Int, eps: Float32 = 0.5](x: Float32) -> Float32: ...
    scale[2](x) + scale[n=3, eps=2.0](x)

CrossGL's generic functions take types only. :func:`instantiate_parameter_values` writes ``scale_2`` and
``scale_3_2_0``, in which each parameter is its value, and calls these. A function called with its defaults alone keeps
its name. A parameter may be a function too (``fn apply[f: fn (Float32) -> Float32](x: Float32)``), or a type that the
call gives; types that a call leaves to its arguments (``dtype`` of ``x: Scalar[dtype]``, and every parameter before
``//``) stay with :mod:`.mojo_generic_functions`.

A comparison of integers in an ``if`` of such a function is decided here, as ``@parameter if`` requires, so a function
that calls itself with other values ends. :data:`_MOST_INSTANCES` bounds one that does not.
"""

from __future__ import annotations

import copy
import operator
import re

from ..common_ast import (
    CallNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    VariableNode,
    VectorConstructorNode,
)
from .mojo_compile_time import (
    _TYPE_TEXTS,
    _is_compile_time,
    compile_time_integer,
    compile_time_text,
)
from .MojoLexer import MojoLexer
from .MojoParser import MojoParser
from .pointer_kernels import split_type_arguments

__all__ = [
    "bound_parameters",
    "instantiate_launched_kernels",
    "instantiate_parameter_values",
]

_MOST_INSTANCES = 512
_CALLED = re.compile(r"^([A-Za-z_]\w*)\[(.*)\]$", re.S)
_WORD = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_STRING = re.compile(r"\"[^\"\\]*\"|'[^'\\]*'")
_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


class _Parameter:
    """One compile-time parameter: its name, its default's text and whether a call may leave it to its arguments."""

    def __init__(self, text, is_inferred):
        declared, equals, default = text.partition("=")
        self.name, _colon, _type = (part.strip() for part in declared.partition(":"))
        self.default = default.strip() if equals else None
        self.is_inferred = is_inferred


def _parameters(function):
    text = getattr(function, "generic_parameters", None)
    if not isinstance(text, str) or not text.strip().startswith("["):
        return []
    parts = split_type_arguments(text.strip()[1:-1])
    inferred = parts.index("//") if "//" in parts else 0
    return [
        _Parameter(part, index < inferred)
        for index, part in enumerate(parts)
        if part not in {"//", "/", "*"}
    ]


def _expression(text):
    """The syntax tree of the expression ``text``."""
    tokens = MojoLexer(f"fn f():\n    return {text}\n").tokenize()
    return MojoParser(tokens).parse().functions[0].body[0].value


def _text(node):
    """The source text of a compile-time argument, or ``None``."""
    if type(node).__name__ == "UnaryOpNode":
        operand = _text(node.operand)
        return operand and f"{node.op}{operand}"
    return compile_time_text(node)


def _simplified(text):
    value = compile_time_integer(text, {})
    return re.sub(r"\s+", " ", text.strip()) if value is None else str(value)


def bound_parameters(parameters, arguments):
    """``{name: text}`` for the compile-time ``arguments`` of a call, defaults included, or ``None``."""
    values, positional = {}, [item for item in parameters if not item.is_inferred]
    for argument in arguments:
        keyword = re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", argument, re.S)
        if keyword:
            values[keyword[1]] = _simplified(keyword[2])
        elif positional:
            values[positional.pop(0).name] = _simplified(argument)
        else:
            return None
    for parameter in parameters:
        if parameter.name not in values and parameter.default is not None:
            values[parameter.name] = _simplified(parameter.default)
    return values


class _Instances:
    def __init__(self, program, refuse):
        self.refuse = refuse
        self.functions = {
            node.name: (node, parameters)
            for node in program.functions
            if isinstance(node, FunctionNode) and (parameters := _parameters(node))
        }
        self.names = {getattr(node, "name", None) for node in program.functions}
        self.made, self.pending, self.replacing = {}, [], {}

    def instance(self, name, arguments):
        """The name of the function ``name`` for the compile-time ``arguments``, or ``None`` to leave the call."""
        function, parameters = self.functions[name]
        values = bound_parameters(parameters, arguments)
        if not values:
            return None
        key = (name, tuple(sorted(values.items())))
        if key in self.made:
            return self.made[key]
        if len(self.made) >= _MOST_INSTANCES:
            self.refuse(
                f"the compile-time parameters of '{name}' take more than {_MOST_INSTANCES} values"
            )
            return None
        if arguments:
            told = [
                values[item.name]
                for item in parameters
                if item.name in values
                and values[item.name] != _simplified(item.default or "")
            ]
            stem = re.sub(r"\W+", "_", "_".join([name, *told])).strip("_")
            stem = re.sub(r"__+", "_", stem) if "__" not in name else stem
            made, index = stem, 1
            while made in self.names:
                made, index = f"{stem}_{index}", index + 1
        else:
            made = name
        self.names.add(made)
        self.made[key] = made
        clone = copy.deepcopy(function)
        clone.name = made
        kept = [item for item in parameters if item.name not in values]
        clone.generic_parameters = self.remaining(function, kept)
        clone = _Substitution(values).function(clone)
        self.replacing.setdefault(name, []).append(clone)
        self.pending.append(clone)
        return made

    @staticmethod
    def remaining(function, kept):
        names = {item.name for item in kept}
        parts = [
            part
            for part in split_type_arguments(function.generic_parameters.strip()[1:-1])
            if part.partition(":")[0].strip() in names
        ]
        return f"[ {' , '.join(parts)} ]" if parts else None

    def calls(self, node, aliases):
        """``node`` with the calls below it naming instances; ``aliases`` are the compile-time names of its function."""
        if isinstance(node, list):
            node[:] = [self.calls(item, aliases) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.calls(item, aliases) for item in node)
        if not hasattr(node, "__dict__"):
            return node
        if _is_compile_time(node) and isinstance(node.name, str):
            text = _text(node.initial_value)
            if text is not None:
                aliases[node.name] = f"({_replaced(text, aliases)})"
        for field, value in list(vars(node).items()):
            if field != "parent" and (
                isinstance(value, (list, tuple)) or hasattr(value, "__dict__")
            ):
                setattr(node, field, self.calls(value, aliases))
        name, arguments = self.called(node)
        if name not in self.functions or arguments is None:
            return node
        made = self.instance(name, [_replaced(text, aliases) for text in arguments])
        return node if made is None else FunctionCallNode(made, node.args)

    @staticmethod
    def called(node):
        """``(name, compile-time argument texts)`` of a call, or ``(None, None)``."""
        if isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            return node.name, []
        if isinstance(node, VectorConstructorNode):
            match = _CALLED.match(str(node.type_name).strip())
            return (match[1], split_type_arguments(match[2])) if match else (None, None)
        if isinstance(node, CallNode):
            callee = node.callee
            array = getattr(callee, "array", None)
            if type(callee).__name__ == "ArrayAccessNode" and isinstance(
                array, VariableNode
            ):
                index = callee.index
                parts = (
                    index.elements if type(index).__name__ == "TupleNode" else [index]
                )
                texts = [_text(part) for part in parts]
                return (None, None) if None in texts else (array.name, texts)
        return None, None


def _replaced(text, values):
    return _WORD.sub(
        lambda match: values[match[0]] if match[0] in values else match[0], text
    )


class _Substitution:
    """The compile-time parameters of a function replaced by ``values``, texts by name."""

    def __init__(self, values):
        self.values = values
        self.nodes = {}

    def function(self, function):
        self.fields(function)
        return function

    def node(self, name):
        if name not in self.nodes:
            self.nodes[name] = _expression(self.values[name])
        return copy.deepcopy(self.nodes[name])

    def fields(self, node):
        for field, value in list(vars(node).items()):
            if field == "parent":
                continue
            if field in _TYPE_TEXTS and isinstance(value, str):
                setattr(node, field, _replaced(value, self.values))
            elif isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, field, self.visit(value))

    def visit(self, node):
        if isinstance(node, list):
            node[:] = [
                statement for item in node for statement in self.statements(item)
            ]
            return node
        if isinstance(node, tuple):
            return tuple(self.visit(item) for item in node)
        if not hasattr(node, "__dict__"):
            return node
        if (
            isinstance(node, VariableNode)
            and not node.vtype
            and node.name in self.values
        ):
            return self.node(node.name)
        if isinstance(node, FunctionCallNode) and node.name in self.values:
            value = self.values[node.name]
            arguments = self.visit(node.args)
            if value.isidentifier():
                return FunctionCallNode(value, arguments)
            return VectorConstructorNode(value, arguments)
        self.fields(node)
        if type(node).__name__ == "TernaryOpNode":
            decided = self.decided(node.condition)
            if decided is not None:
                return node.true_expr if decided else node.false_expr
        return node

    def statements(self, node):
        """``node`` replaced, as a list: an ``if`` that its condition decides is the statements of one branch."""
        node = self.visit(node)
        if not isinstance(node, IfNode):
            return [node]
        decided = self.decided(node.condition)
        if decided is None:
            return [node]
        body = node.if_body if decided else node.else_body
        return body if isinstance(body, list) else [] if body is None else [body]

    @classmethod
    def decided(cls, condition):
        """Whether ``condition`` holds, or ``None`` where that depends on more than numbers, strings and Booleans."""
        if isinstance(condition, VariableNode) and condition.name in {"True", "False"}:
            return condition.name == "True"
        if condition in ("True", "False", "true", "false"):
            return condition.lower() == "true"
        operation = getattr(condition, "op", None)
        if operation in ("not", "!") and hasattr(condition, "operand"):
            decided = cls.decided(condition.operand)
            return None if decided is None else not decided
        if not hasattr(condition, "left"):
            return None
        if operation in ("and", "&&", "or", "||"):
            sides = cls.decided(condition.left), cls.decided(condition.right)
            settles = operation in ("or", "||")
            if sides[0] is settles:
                return settles
            return None if None in sides else sides[1]
        compare = _COMPARISONS.get(operation)
        sides = [_text(condition.left), _text(condition.right)]
        if compare is None or None in sides:
            return None
        if all(_STRING.fullmatch(side) for side in sides):
            return compare(sides[0][1:-1], sides[1][1:-1])
        left, right = (compile_time_integer(side, {}) for side in sides)
        return None if left is None or right is None else compare(left, right)


def _nodes(root):
    pending = [root]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(reversed(node))
        elif hasattr(node, "__dict__"):
            yield node
            pending.extend(
                value for name, value in vars(node).items() if name != "parent"
            )


def instantiate_launched_kernels(program, launches, refuse) -> None:
    """Write the kernel of ``ctx.enqueue_function[blur[3], blur[3]](...)`` as ``blur_3``, which the launch names.

    ``launches`` holds the names of the methods that launch a kernel.
    """
    instances = _Instances(program, refuse)
    if not instances.functions:
        return
    for function in list(program.functions):
        if not isinstance(function, FunctionNode):
            continue
        aliases = {}
        for node in _nodes(function.body or []):
            if _is_compile_time(node) and isinstance(node.name, str):
                text = _text(node.initial_value)
                if text is not None:
                    aliases[node.name] = f"({_replaced(text, aliases)})"
            callee = getattr(node, "callee", None)
            if (
                type(callee).__name__ != "ArrayAccessNode"
                or getattr(callee.array, "member", None) not in launches
            ):
                continue
            index = callee.index
            parts = index.elements if type(index).__name__ == "TupleNode" else [index]
            launched = []
            for part in parts:
                name, arguments = instances.called(CallNode(part, []))
                made = None
                if name in instances.functions:
                    texts = [_replaced(text, aliases) for text in arguments]
                    made = instances.instance(name, texts)
                launched.append(VariableNode("", made) if made else part)
            if type(index).__name__ == "TupleNode":
                index.elements = launched
            else:
                callee.index = launched[0]
    program.functions.extend(instances.pending)


def instantiate_parameter_values(program, refuse) -> None:
    """Write the functions of ``program`` with compile-time values once for each use; ``refuse`` records a reason."""
    instances = _Instances(program, refuse)
    if not instances.functions:
        return
    for node in program.functions:
        if getattr(node, "name", None) not in instances.functions:
            instances.calls(node, {})
    while instances.pending:
        instances.calls(instances.pending.pop(), {})
    functions = []
    for node in program.functions:
        name = getattr(node, "name", None)
        if name not in instances.functions:
            functions.append(node)
        elif name in instances.replacing:
            functions.extend(instances.replacing[name])
        elif not _needs_values(node, instances.functions[name][1]):
            functions.append(node)
    program.functions = functions


def _needs_values(function, parameters):
    """Whether a parameter of ``function``, which nothing calls, has no value and no argument that tells it."""
    told = " ".join(str(parameter.vtype) for parameter in function.params or [])
    return any(
        item.default is None and item.name not in _WORD.findall(told)
        for item in parameters
    )
