"""Pointer locals that a helper points somewhere first, for the passes that write pointers as indices.

``device float* a; fill(m, a);`` where ``fill`` takes ``a`` by reference and sets it to ``m + 4`` declares a pointer
that the calling function gives no memory itself. HLSL, GLSL, SPIR-V and the other targets without pointers bind each
pointer parameter to the memory its argument points into, so :mod:`.memory_pointers` has to know that of ``a`` at the
call. :func:`aim_references` declares it as ``device float* a = m;``. Nothing can read the pointer's value before the
call, so the initial value changes no program with defined behaviour.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from .hub_types import call_name
from .memory_places import pointee_type
from .rewrite import clone

__all__ = ["aim_references"]


def _pointer_root(value):
    """The variable that the pointer expression ``value`` is an offset from, or ``None``."""
    while True:
        if isinstance(value, A.IdentifierNode):
            return value.name
        if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            value = value.left
        elif (
            isinstance(value, A.UnaryOpNode)
            and value.operator == "&"
            and isinstance(value.operand, A.ArrayAccessNode)
        ):
            value = value.operand.array_expr
        else:
            return None


class _Helpers:
    """The functions of a program by name, and the parameters their reference parameters are pointed at."""

    def __init__(self, program):
        self.named = {}
        self.nodes = {}
        for function in program_function_nodes(program):
            if isinstance(getattr(function, "body", None), A.BlockNode):
                self.named.setdefault(function.name, []).append(function)
                self.nodes[id(function)] = list(function_body_nodes(function))
        self.sources = {}

    def called(self, call):
        """The only function that ``call`` can name, or ``None``."""
        found = [
            function
            for function in self.named.get(call_name(call), [])
            if len(function.parameters or []) == len(call.arguments)
        ]
        return found[0] if len(found) == 1 else None

    def source(self, function, index):
        """The index of the parameter into whose memory ``function`` points its parameter ``index``, or ``None``."""
        key = id(function), index
        if key not in self.sources:
            self.sources[key] = None  # A recursive call names no other memory.
            names = [parameter.name for parameter in function.parameters]
            root = self.target(function, names[index], names)
            self.sources[key] = names.index(root) if root is not None else None
        return self.sources[key]

    def target(self, function, name, among):
        """The variable of ``among`` whose memory ``function`` points its pointer ``name`` into, or ``None``."""
        for node in self.nodes[id(function)]:
            root = None
            if isinstance(node, A.AssignmentNode):
                if node.operator == "=" and _pointer_root(node.target) == name:
                    if isinstance(node.target, A.IdentifierNode):
                        root = _pointer_root(node.value)
            elif isinstance(node, A.FunctionCallNode):
                root = self.passed(node, name)
            if root != name and root in among:
                return root
        return None

    def passed(self, call, name):
        """The variable whose memory ``call`` points its reference argument ``name`` into, or ``None``."""
        arguments = call.arguments
        for index, argument in enumerate(arguments):
            if isinstance(argument, A.IdentifierNode) and argument.name == name:
                callee = self.called(call)
                if callee is None or not _is_pointer_reference(callee, index):
                    continue
                source = self.source(callee, index)
                if source is not None:
                    return _pointer_root(arguments[source])
        return None


def _is_pointer_reference(function, index):
    parameter = function.parameters[index]
    qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
    return bool(qualifiers & {"inout", "out"}) and (
        pointee_type(parameter, "param_type") is not None
    )


def aim_references(program):
    """Give the pointer locals of ``program`` that only a helper points somewhere the memory it points them into."""
    # A direct assignment already excludes the local below. Only a
    # call to a helper taking a pointer by reference can supply its root.
    if not any(
        _is_pointer_reference(function, index)
        for function in program_function_nodes(program)
        if isinstance(getattr(function, "body", None), A.BlockNode)
        for index in range(len(function.parameters or ()))
    ):
        return
    helpers = _Helpers(program)
    for functions in helpers.named.values():
        for function in functions:
            nodes = helpers.nodes[id(function)]
            assigned = {
                node.target.name
                for node in nodes
                if isinstance(node, A.AssignmentNode)
                and isinstance(node.target, A.IdentifierNode)
            }
            parameters = {parameter.name for parameter in function.parameters or []}
            for node in nodes:
                if (
                    isinstance(node, A.VariableNode)
                    and node.initial_value is None
                    and node.name not in assigned
                    and pointee_type(node, "var_type") is not None
                ):
                    root = helpers.target(function, node.name, parameters)
                    if root is not None:
                        node.initial_value = clone(A.IdentifierNode(root))
