"""Array parameters that are given the address of an element, which makes them pointers.

C and Metal adjust a parameter declared ``thread long idx[4]`` to ``thread long* idx``, so PyTorch's
``offset_from_coord(&pos[0], strides, ndim)`` and ``offset_from_coord(pos, strides, ndim)`` mean the same. The importers
keep the array, which is right where every call passes a whole one: GLSL, SPIR-V and the others copy it in and out. Given
``&pos[0]`` or a longer array, they wrote text that the target's compiler rejects, or refused the call.

:func:`point_array_parameters` declares such a parameter, and one that its function moves (``idx += 1``), as the pointer
it is. The passes and generators that follow write a pointer into an array as the array and an index. Metal has both
forms, and CrossGL output keeps the source's.
"""

from __future__ import annotations

from .. import ast as A
from .binding_constants import _ConstantTable, _Unresolved
from .hub_types import call_name, element_type_node, iter_functions
from .pointer_places import is_pointer_type
from .scoped_walk import ScopedWalker

__all__ = ["point_array_parameters"]

_KEEP = frozenset({"metal", "msl", "cgl", "crossgl"})
_SPACES = ("thread", "threadgroup", "device", "constant")
_COPIED = frozenset({"in", "out", "inout"})


def point_array_parameters(program, target) -> None:
    """Declare each array parameter as a pointer that some call passes one to, or that its function moves."""
    if str(target or "").lower() in _KEEP or not isinstance(program, A.ShaderNode):
        return
    functions = {}
    for function in iter_functions(program):
        key = (function.name, len(function.parameters or []))
        functions.setdefault(key, []).append(function)
    if not any(_arrays(function) for group in functions.values() for function in group):
        return
    # A parameter that became a pointer is one where its function passes it on.
    while True:
        walker = _PointerArguments(program, functions)
        walker.run_program()
        if not walker.found:
            return
        for parameter in walker.found.values():
            _declare_pointer(parameter)


def _arrays(function):
    """The positions of the array parameters of ``function`` that C reads as a pointer to a number or structure."""
    return [
        index
        for index, parameter in enumerate(function.parameters or [])
        if isinstance(parameter.param_type, A.ArrayType)
        and parameter.param_type.size is not None
        and not isinstance(
            parameter.param_type.element_type, (A.ArrayType, A.PointerType)
        )
        and _space(parameter) is not None
    ]


def _space(parameter):
    qualifiers = {str(q).lower() for q in getattr(parameter, "qualifiers", None) or []}
    return next((space for space in _SPACES if space in qualifiers), None)


def _declare_pointer(parameter):
    qualifiers = [str(q) for q in parameter.qualifiers]
    parameter.param_type = A.PointerType(
        parameter.param_type.element_type,
        is_mutable="const" not in qualifiers,
        address_space=_space(parameter),
    )
    parameter.qualifiers = [q for q in qualifiers if q.lower() not in _COPIED]


class _PointerArguments(ScopedWalker):
    """The array parameters that a call passes a pointer to, or that are moved."""

    def __init__(self, program, functions):
        super().__init__(program)
        self.functions = functions
        self.constants = _ConstantTable(program)
        self.own = []
        self.found = {}

    def run(self, function, stage):
        self.own = [function.parameters[index] for index in _arrays(function)]
        super().run(function, stage)

    def visit(self, node):
        if isinstance(node, A.AssignmentNode):
            self.moved(node.target)
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            self.moved(node.operand)
        elif isinstance(node, A.FunctionCallNode):
            self.passed(node)

    def moved(self, target):
        if isinstance(target, A.IdentifierNode):
            found = self.scope.node_type(target)
            for parameter in self.own:
                if parameter.name == target.name and parameter.param_type is found:
                    self.found[id(parameter)] = parameter

    def passed(self, node):
        arguments = node.arguments or []
        group = self.functions.get((call_name(node), len(arguments)), ())
        if len(group) != 1:
            return
        for index in _arrays(group[0]):
            parameter = group[0].parameters[index]
            if self.is_pointer(arguments[index]) or self.is_longer(
                arguments[index], parameter
            ):
                self.found[id(parameter)] = parameter

    def is_pointer(self, value):
        if isinstance(value, A.UnaryOpNode) and value.operator == "&":
            return isinstance(value.operand, A.ArrayAccessNode)
        if isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
            found = self.scope.node_type(value.left)
            return self.is_pointer(value.left) or element_type_node(found) is not None
        return is_pointer_type(self.scope.node_type(value))

    def is_longer(self, value, parameter):
        """Whether ``value`` is an array of another known length than ``parameter``, which cannot be copied to it."""
        lengths = [
            self.length(found)
            for found in (self.scope.node_type(value), parameter.param_type)
        ]
        return None not in lengths and lengths[0] != lengths[1]

    def length(self, found):
        size = found.size if isinstance(found, A.ArrayType) else None
        if size is None or isinstance(size, int):
            return size
        try:
            return self.constants.evaluate(size)
        except _Unresolved:
            return None
