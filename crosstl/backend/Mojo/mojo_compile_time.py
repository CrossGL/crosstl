"""Mojo ``comptime`` names of types and sizes, written where the program uses them.

``comptime Real = Float32`` names a type and ``comptime N = 4`` a size, and a type text can hold either
(``Array[Real, N * 2]``). CrossGL has neither type names of this kind nor arithmetic in an importer's type texts, so
:func:`resolve_compile_time_names` replaces each name of a type with the type and each array size with its value.
``Self`` inside a structure is the structure. A name that a function declares again (a parameter, a local variable or
a compile-time parameter of its own) keeps its own meaning there.
"""

from __future__ import annotations

import ast as python_syntax
import copy
import operator
import re

from ..common_ast import VariableNode, VectorConstructorNode
from .pointer_kernels import split_type_arguments

__all__ = ["compile_time_integer", "compile_time_text", "resolve_compile_time_names"]

_TYPE_TEXTS = ("vtype", "return_type", "type_name", "vector_type", "target_type")
_PARAMETERIZED_TYPES = {"Array", "InlineArray", "SIMD", "Scalar", "UnsafePointer"}
_SIZED_TYPES = re.compile(r"\b(?:Inline)?Array\[|\bSIMD\[|\bstack_allocation\[")
_NAME = re.compile(r"(?<![\w.`])[A-Za-z_]\w*")
_MATERIALIZED = re.compile(r"^materialize\[\s*([A-Za-z_]\w*)\s*\]$")
_PARAMETER = re.compile(r"(?:^\[|,)\s*([A-Za-z_]\w*)\s*:")
_OPERATIONS = {
    python_syntax.Add: operator.add,
    python_syntax.Sub: operator.sub,
    python_syntax.Mult: operator.mul,
    python_syntax.FloorDiv: operator.floordiv,
    python_syntax.Mod: operator.mod,
    python_syntax.LShift: operator.lshift,
    python_syntax.RShift: operator.rshift,
}


def _kind(node) -> str:
    return type(node).__name__


def _is_compile_time(node) -> bool:
    return _kind(node) == "VariableDeclarationNode" and bool(
        getattr(node, "is_comptime", False) or getattr(node, "is_alias", False)
    )


def compile_time_text(node) -> str | None:
    """The source text of a type or of integer arithmetic, else ``None``."""
    if isinstance(node, (str, int)) and not isinstance(node, bool):
        return str(node)
    kind = _kind(node)
    if kind == "VariableNode":
        return None if node.vtype else node.name
    if kind == "MemberAccessNode":
        receiver = compile_time_text(node.object)
        return receiver and f"{receiver}.{node.member}"
    if kind == "ArrayAccessNode":
        parts = (
            node.index.elements if _kind(node.index) == "TupleNode" else [node.index]
        )
        texts = [compile_time_text(node.array), *map(compile_time_text, parts)]
        return None if None in texts else f"{texts[0]}[{', '.join(texts[1:])}]"
    if kind == "BinaryOpNode":
        sides = compile_time_text(node.left), compile_time_text(node.right)
        return None if None in sides else f"({sides[0]} {node.op} {sides[1]})"
    if kind == "UnaryOpNode":
        operand = compile_time_text(node.operand)
        return operand and f"({node.op}{operand})"
    if kind == "FunctionCallNode" and node.name == "Int" and len(node.args or []) == 1:
        return compile_time_text(node.args[0])
    return None


def compile_time_integer(text, sizes) -> int | None:
    """The value of the integer arithmetic ``text`` over the names in ``sizes``, else ``None``."""
    try:
        root = python_syntax.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None

    def value(node):
        if isinstance(node, python_syntax.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, python_syntax.Name):
            return sizes.get(node.id)
        if isinstance(node, python_syntax.UnaryOp) and isinstance(
            node.op, python_syntax.USub
        ):
            operand = value(node.operand)
            return None if operand is None else -operand
        if isinstance(node, python_syntax.BinOp):
            left, right = value(node.left), value(node.right)
            operation = _OPERATIONS.get(type(node.op))
            if None in (left, right, operation):
                return None
            try:
                return operation(left, right)
            except (ValueError, ZeroDivisionError):
                return None
        return None

    return value(root)


class _Names:
    """The compile-time names in scope: ``types`` by the nodes and texts they stand for, ``sizes`` by value."""

    def __init__(self, known_type, types=None, sizes=None):
        self.known_type = known_type
        self.types = dict(types or {})
        self.sizes = dict(sizes or {})

    def without(self, names):
        """A copy in which ``names`` have a meaning of their own."""
        return _Names(
            self.known_type,
            {name: value for name, value in self.types.items() if name not in names},
            {name: value for name, value in self.sizes.items() if name not in names},
        )

    def declare(self, declaration) -> bool:
        """Record a ``comptime`` declaration; ``True`` when it names a type, which has no value to declare."""
        name, value = declaration.name, declaration.initial_value
        if not isinstance(name, str) or value is None:
            return False
        text = compile_time_text(value)
        if text is None:
            return False
        if self.is_type(value) and not declaration.vtype:
            self.types[name] = (self.rewrite(copy.deepcopy(value)), self.resolve(text))
            return True
        size = compile_time_integer(text, self.sizes)
        if size is not None:
            self.sizes[name] = size
        return False

    def is_type(self, node) -> bool:
        if _kind(node) == "VariableNode":
            return node.name in self.types or self.known_type(node.name)
        if _kind(node) == "MemberAccessNode":
            return getattr(node.object, "name", None) == "DType"
        return (
            _kind(node) == "ArrayAccessNode"
            and _kind(node.array) == "VariableNode"
            and node.array.name in _PARAMETERIZED_TYPES
        )

    def resolve(self, text: str) -> str:
        """The type ``text`` with the types its names stand for, and the values of its array sizes."""
        if self.types:
            text = _NAME.sub(
                lambda match: (
                    self.types[match.group(0)][1]
                    if match.group(0) in self.types
                    else match.group(0)
                ),
                text,
            )
        position = 0
        while match := _SIZED_TYPES.search(text, position):
            position = match.end()
            depth, end = 1, position
            while end < len(text) and depth:
                depth += {"[": 1, "]": -1}.get(text[end], 0)
                end += 1
            if depth:
                break
            parts = split_type_arguments(text[position : end - 1])
            parts = [
                (
                    part
                    if part.isdigit()
                    or (size := compile_time_integer(part, self.sizes)) is None
                    else str(size)
                )
                for part in parts
            ]
            text = f"{text[:position]}{', '.join(parts)}{text[end - 1:]}"
        return text

    def rewrite(self, node):
        """``node`` with every name of a type below it replaced, in place where its class stays the same."""
        if isinstance(node, list):
            node[:] = [
                self.rewrite(item) for item in node if not self.is_type_name(item)
            ]
            return node
        if isinstance(node, tuple):
            return tuple(self.rewrite(item) for item in node)
        if not hasattr(node, "__dict__"):
            return node
        kind = _kind(node)
        if kind == "FunctionNode":
            return self.rewrite_function(node)
        if kind in {"StructNode", "ClassNode"}:
            own = _Names(self.known_type, self.types, self.sizes)
            own.types["Self"] = (VariableNode("", node.name), node.name)
            own.rewrite_fields(node)
            return node
        if kind == "VariableNode" and not node.vtype and node.name in self.types:
            return copy.deepcopy(self.types[node.name][0])
        if kind == "FunctionCallNode" and node.name in self.types:
            text = self.types[node.name][1]
            arguments = self.rewrite(node.args)
            if "[" in text:
                return VectorConstructorNode(text, arguments)
            node.name, node.args = text, arguments
            return node
        self.rewrite_fields(node)
        if kind == "VectorConstructorNode":
            materialized = _MATERIALIZED.match(node.type_name)
            if materialized and not node.args:
                # A run-time copy of a compile-time value is that value.
                return VariableNode("", materialized.group(1))
        elif kind == "CallNode" and not node.args:
            called = node.callee
            if (
                type(called).__name__ == "ArrayAccessNode"
                and getattr(called.array, "name", None) == "materialize"
                and isinstance(getattr(called.index, "name", None), str)
            ):
                return VariableNode("", called.index.name)
        return node

    def is_type_name(self, node) -> bool:
        """Whether ``node`` declares a name of a type, which is recorded and has no other effect."""
        return _is_compile_time(node) and self.declare(node)

    def rewrite_fields(self, node):
        for name, value in list(vars(node).items()):
            if name in _TYPE_TEXTS and isinstance(value, str):
                setattr(node, name, self.resolve(value))
            elif name != "parent" and isinstance(value, (list, tuple)):
                setattr(node, name, self.rewrite(value))
            elif name != "parent" and hasattr(value, "__dict__"):
                setattr(node, name, self.rewrite(value))

    def rewrite_function(self, function):
        declared = getattr(function, "generic_parameters", None)
        own = (
            set(_PARAMETER.findall(declared.replace("[ ", "[")))
            if isinstance(declared, str)
            else set()
        )
        own.update(parameter.name for parameter in function.params or [])
        own.update(_declared_names(function.body))
        inner = self.without(own)
        inner.rewrite_fields(function)
        return function


def _declared_names(body):
    """The names of the run-time variables that ``body`` declares."""
    names, pending = set(), [body]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
        elif hasattr(node, "__dict__"):
            if _kind(node) == "VariableDeclarationNode":
                names.update(
                    name
                    for name in (
                        [getattr(item, "name", None) for item in node.name.elements]
                        if _kind(node.name) == "TupleNode"
                        else [node.name]
                    )
                    if isinstance(name, str)
                )
            pending.extend(
                value for key, value in vars(node).items() if key != "parent"
            )
    return names


def resolve_compile_time_names(program, known_type):
    """Replace the compile-time names of types and sizes in ``program``; ``known_type`` tells the name of a type."""
    names = _Names(known_type)
    aliases = [
        declaration
        for declaration in getattr(program, "global_variables", None) or []
        if _is_compile_time(declaration) and names.declare(declaration)
    ]
    kept = lambda node: not any(node is alias for alias in aliases)  # noqa: E731
    for field in ("global_variables", "functions"):
        nodes = getattr(program, field, None)
        if nodes:
            setattr(
                program, field, [names.rewrite(node) for node in nodes if kept(node)]
            )
