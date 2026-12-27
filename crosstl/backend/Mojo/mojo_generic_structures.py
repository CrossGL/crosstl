"""Mojo structures with compile-time parameters, written once for the values of each use.

::

    struct Grid[width: Int, T: DType = DType.float32]:
        var data: UnsafePointer[Scalar[Self.T]]
        fn __getitem__(self, row: Int, column: Int) -> Scalar[Self.T]: ...

    var grid = Grid[8](data)

CrossGL's structures have no parameters that are values. :func:`instantiate_structures` writes ``Grid_8``, in which each
parameter is its value, and names it wherever the program names ``Grid[8]``: in the types of parameters, members and
variables, in constructors and in calls of static methods. A structure that is used without all its values, such as one
whose constructor's arguments tell them, stays as it is.
"""

from __future__ import annotations

import copy
import re

from ..common_ast import CallNode, FunctionCallNode, StructNode, VariableNode
from .mojo_compile_time import _TYPE_TEXTS, _is_compile_time
from .mojo_parameter_values import (
    _MOST_INSTANCES,
    _parameters,
    _replaced,
    _Substitution,
    _text,
    bound_parameters,
)
from .pointer_kernels import split_type_arguments

__all__ = ["instantiate_structures"]

_NAMED = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\[")
_OWN = re.compile(r"\b[Ss]elf\s*\.\s*([A-Za-z_]\w*)")


class _MemberSubstitution(_Substitution):
    """The parameters of a structure replaced by their values, also where a method writes ``Self.width``."""

    def fields(self, node):
        for field in _TYPE_TEXTS:
            text = getattr(node, field, None)
            if isinstance(text, str):
                setattr(node, field, self.own(text))
        super().fields(node)

    def own(self, text):
        return _OWN.sub(
            lambda match: (
                self.values[match[1]] if match[1] in self.values else match[0]
            ),
            text,
        )

    def visit(self, node):
        if (
            type(node).__name__ == "MemberAccessNode"
            and isinstance(node.object, VariableNode)
            and node.object.name in ("self", "Self")
            and node.member in self.values
        ):
            return self.node(node.member)
        return super().visit(node)


def _closing(text, start):
    """The index of the ``]`` that closes the ``[`` at ``start``, or ``None``."""
    depth = 0
    for index in range(start, len(text)):
        depth += (text[index] == "[") - (text[index] == "]")
        if not depth:
            return index
    return None


class _Structures:
    def __init__(self, program, refuse):
        self.refuse = refuse
        self.structures = {
            node.name: (node, parameters)
            for node in program.functions
            if isinstance(node, StructNode) and (parameters := _parameters(node))
        }
        self.names = {getattr(node, "name", None) for node in program.functions}
        self.made, self.pending, self.replacing = {}, [], {}

    def instance(self, name, arguments):
        """The name of the structure ``name`` for ``arguments``, or ``None`` where they leave a parameter open."""
        structure, parameters = self.structures[name]
        values = bound_parameters(parameters, arguments)
        if values is None or any(item.name not in values for item in parameters):
            return None
        key = (name, tuple(sorted(values.items())))
        if key in self.made:
            return self.made[key]
        if len(self.made) >= _MOST_INSTANCES:
            self.refuse(
                f"the compile-time parameters of '{name}' take more than {_MOST_INSTANCES} values"
            )
            return None
        told = [values[item.name].replace("DType.", "") for item in parameters]
        stem = re.sub(r"_+", "_", re.sub(r"\W+", "_", "_".join([name, *told]))).strip(
            "_"
        )
        made, index = stem, 1
        while made in self.names:
            made, index = f"{stem}_{index}", index + 1
        self.names.add(made)
        self.made[key] = made
        clone = copy.deepcopy(structure)
        clone.name = made
        clone.generic_parameters = None
        _MemberSubstitution(values).function(clone)
        self.replacing.setdefault(name, []).append(clone)
        self.pending.append(clone)
        return made

    def text(self, text, aliases):
        """The type ``text`` with each structure that has parameters as its instance."""
        done, start = "", 0
        while (match := _NAMED.search(text, start)) is not None:
            closed = _closing(text, match.end() - 1)
            if closed is None:
                break
            inner = self.text(text[match.end() : closed], aliases)
            made = None
            if match[1] in self.structures:
                arguments = split_type_arguments(_replaced(inner, aliases))
                made = self.instance(match[1], arguments)
            done += text[start : match.start()]
            done += made or f"{text[match.start() : match.end()]}{inner}]"
            start = closed + 1
        done += text[start:]
        if done.strip() in self.structures:
            return self.instance(done.strip(), []) or done
        return done

    def uses(self, node, aliases):
        """``node`` with the uses below it naming instances; ``aliases`` are the compile-time names of its function."""
        if isinstance(node, list):
            node[:] = [self.uses(item, aliases) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.uses(item, aliases) for item in node)
        if not hasattr(node, "__dict__"):
            return node
        if _is_compile_time(node) and isinstance(node.name, str):
            text = _text(node.initial_value)
            if text is not None:
                aliases[node.name] = f"({_replaced(text, aliases)})"
        for field, value in list(vars(node).items()):
            if field == "parent":
                continue
            if field in _TYPE_TEXTS and isinstance(value, str):
                setattr(node, field, self.text(value, aliases))
            elif isinstance(value, (list, tuple)) or hasattr(value, "__dict__"):
                setattr(node, field, self.uses(value, aliases))
        kind = type(node).__name__
        if kind == "VectorConstructorNode" and node.type_name in self.made.values():
            return FunctionCallNode(node.type_name, node.args)
        if isinstance(node, FunctionCallNode) and node.name in self.structures:
            made = self.instance(node.name, [])
            return FunctionCallNode(made, node.args) if made else node
        if kind == "ArrayAccessNode" and isinstance(node.array, VariableNode):
            text = _text(node) if node.array.name in self.structures else None
            made = text and self.text(text, aliases)
            return VariableNode("", made) if made in self.made.values() else node
        if isinstance(node, CallNode) and isinstance(node.callee, VariableNode):
            if node.callee.name in self.made.values():
                return FunctionCallNode(node.callee.name, node.args)
        return node


def instantiate_structures(program, refuse) -> None:
    """Write the structures of ``program`` with parameters once for each use; ``refuse`` records a reason."""
    structures = _Structures(program, refuse)
    if not structures.structures:
        return
    shared = {}
    structures.uses(getattr(program, "global_variables", None) or [], shared)
    for node in program.functions:
        if getattr(node, "name", None) not in structures.structures:
            structures.uses(node, dict(shared))
    while structures.pending:
        structures.uses(structures.pending.pop(), dict(shared))
    program.functions = [
        item
        for node in program.functions
        for item in structures.replacing.get(getattr(node, "name", None), (node,))
    ]
