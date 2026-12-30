"""Pointers to an array object or a mesh payload that a function only accesses the object with, as references.

``array<float, 3>`` (MSL 4, section 2.12) is a class, so a pointer to one never points to its elements. slangc hands an
array to a function in that way::

    void scale(array<float, 3> thread* values) { (*values)[0] *= 2; }
    scale(&weights);

CrossGL has no pointer to an array. A parameter that no function moves, compares or stores names the array itself, as
``thread array<float, 3>& values`` does. :func:`refer_to_array_objects` runs once over the parsed unit and writes it
so, in the function and in its calls. (:mod:`.array_pointers` handles ``thread float (*rows)[3]``.)

An object function may take its payload in either form too (MSL 4, section 5.2.3.8): ``object_data Payload* payload
[[payload]]`` is the ``object_data Payload& payload`` that :mod:`.mesh_import` reads.
"""

from __future__ import annotations

import re

from .MetalAst import (
    AssignmentNode,
    FunctionCallNode,
    MemberAccessNode,
    UnaryOpNode,
    VariableNode,
)
from .program_contexts import is_unary, is_variable, nodes_of, replace_nodes

__all__ = ["refer_to_array_objects"]

_ARRAY = re.compile(r"(?:(?:::)?metal::)?array<.*>")


def _array_aliases(ast):
    """The names that ``typedef`` and ``using`` give to array types."""
    aliases = set()
    for alias in ast.typedefs or []:
        if _ARRAY.fullmatch(str(alias.alias_type or "").strip()):
            aliases.add(alias.name)
    return aliases


def _points_to_an_object(parameter, aliases):
    """Whether ``parameter`` is a pointer to an array object or to the payload of a mesh pipeline."""
    declared = str(parameter.vtype or "").strip()
    if getattr(parameter, "array_sizes", None):
        return False
    if parameter.attributes:
        return declared.endswith("*") and any(
            getattr(attribute, "name", None) == "payload"
            for attribute in parameter.attributes
        )
    if not declared.endswith("*"):
        return False
    pointee = declared[:-1].strip()
    return pointee in aliases or _ARRAY.fullmatch(pointee) is not None


class _Pointers:
    def __init__(self, functions, aliases):
        self.functions = functions
        self.by_name = {}
        for function in functions:
            self.by_name.setdefault(function.name, []).append(function)
        # (id(function), name) -> the parameter
        self.found = {
            (id(function), parameter.name): parameter
            for function in functions
            for parameter in function.params or []
            if _points_to_an_object(parameter, aliases)
        }

    def receiver(self, call, position):
        """The key of the parameter that takes the argument of ``call`` at ``position``, or ``None``."""
        called = self.by_name.get(call.name, [])
        if len(called) != 1 or position >= len(called[0].params):
            return None
        return id(called[0]), called[0].params[position].name

    def run(self):
        for function in self.functions:
            if len(self.by_name[function.name]) != 1:
                for parameter in function.params or []:
                    self.found.pop((id(function), parameter.name), None)
        if not self.found:
            return
        nodes = {id(f): list(nodes_of([f.params, f.body])) for f in self.functions}
        while self.drop_moved(nodes):
            pass
        for function in self.functions:
            self.rewrite(function, nodes[id(function)])
        for parameter in self.found.values():
            parameter.vtype = str(parameter.vtype).strip()[:-1].rstrip() + "&"

    def drop_moved(self, nodes):
        """Drop the parameters with a use that a reference does not have; whether there was one."""
        before = len(self.found)
        for function in self.functions:
            own = {name for owner, name in self.found if owner == id(function)}
            if not own:
                continue
            accepted, declared = set(), set()
            for node in nodes[id(function)]:
                if is_unary(node, "*"):
                    accepted.add(id(node.operand))
                elif isinstance(node, MemberAccessNode) and node.is_pointer:
                    accepted.add(id(node.object))
                elif isinstance(node, FunctionCallNode):
                    accepted |= {
                        id(argument)
                        for position, argument in enumerate(node.args)
                        if self.receiver(node, position) in self.found
                    }
            parameters = {id(parameter) for parameter in function.params}
            for node in nodes[id(function)]:
                if not isinstance(node, VariableNode) or node.name not in own:
                    continue
                if is_variable(node):
                    if id(node) not in accepted:
                        declared.add(node.name)
                elif id(node) not in parameters:
                    declared.add(node.name)
            for name in declared:
                del self.found[(id(function), name)]
        return len(self.found) != before

    def rewrite(self, function, nodes):
        own = {name for owner, name in self.found if owner == id(function)}
        for node in nodes:
            if isinstance(node, FunctionCallNode):
                node.args = [
                    (
                        self.referenced(argument, own)
                        if self.receiver(node, position) in self.found
                        else argument
                    )
                    for position, argument in enumerate(node.args)
                ]
            elif (
                isinstance(node, MemberAccessNode)
                and is_variable(node.object)
                and node.object.name in own
            ):
                node.is_pointer = False
        if own:
            replace_nodes(
                function.body,
                lambda node: (
                    node.operand
                    if is_unary(node, "*")
                    and is_variable(node.operand)
                    and node.operand.name in own
                    else None
                ),
            )

    @staticmethod
    def referenced(argument, own):
        """The array that the pointer ``argument`` points to."""
        if is_unary(argument, "&"):
            return argument.operand
        if is_variable(argument) and argument.name in own:
            return argument
        return UnaryOpNode("*", argument)


def refer_to_array_objects(ast):
    """Write the parameters of ``ast`` that only give access to an array object or a payload as references."""
    functions = [f for f in ast.functions or [] if f.body is not None]
    _Pointers(functions, _array_aliases(ast)).run()
    for function in functions:
        _mark_copied_arrays(function)


def _mark_copied_arrays(function):
    """Mark the reference parameters that ``function`` copies as a whole, as ``to = from`` does with arrays."""
    references = {
        p.name: p for p in function.params or [] if str(p.vtype).endswith("&")
    }
    if not references:
        return
    for node in nodes_of(function.body):
        if isinstance(node, AssignmentNode):
            for side in (node.left, node.right):
                if is_variable(side) and side.name in references:
                    references[side.name].is_copied_whole = True
