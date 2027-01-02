"""The types that HLSL gives the operands of 16-bit arithmetic and literals in front of a shift, written as casts.

An unsuffixed literal has no type of its own in HLSL. DXC gives it the type of the operand beside it, so with a
``float16_t h`` and a ``uint16_t u`` both ``h * 0.1`` and ``u + 1`` are computed in 16 bits: the first multiplies by the
binary16 value nearest to 0.1, the second is 0 for a ``u`` of 65535. CrossGL reads ``0.1`` as a ``float`` and ``1`` as an
``int``, as GLSL and C++ do, and those operations gave other values. DXC also differs from them in which type wins:

- an unsigned operand makes the operation unsigned, whatever the widths, so ``int16_t + uint16_t`` is a ``uint16_t`` and
  ``uint16_t + int`` a ``uint``;
- a suffixed literal has a type, ``h * 0.1f`` is a ``float`` operation and ``u + 1u`` a ``uint`` one. The suffix does not
  reach CrossGL, so the other operand is converted;
- ``1.0h`` is a ``half``, which the parser writes as a cast.

:func:`convert_narrow_operands` rewrites a program that names 16-bit types. An operand is cast where CrossGL would
choose another type and is left alone otherwise, for example in ``h * f`` with a ``float f``. ``b.Store(a, u + 1)`` stores
as many bytes as its value's type has, so such a call gets its template argument here too.

An unsuffixed literal that is shifted by a ``uint`` is a ``uint`` as well: ``(1 << u) - 5`` is never negative and
``-1 >> u`` shifts zeros in. Shifted by any other type, it is an ``int``.
"""

from __future__ import annotations

import re
import sys
from collections import ChainMap

from ..common_ast import (
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    TernaryOpNode,
    VariableNode,
)
from .DirectxAst import IntegerLiteral
from .expression_types import is_untyped_literal, numeric_shape, numeric_type
from .program_types import ProgramTypes, fields, is_node, strings

__all__ = ["convert_narrow_operands"]

_NARROW_NAME = re.compile(r"\b(?:half|float16_t|u?int16_t)(?:[1-4](?:x[1-4])?)?\b")
_INTEGERS = {"int16_t": 16, "uint16_t": 16, "int": 32, "uint": 32}
_NARROW = frozenset({"float16_t", "int16_t", "uint16_t"})
_COMMON_TYPE = frozenset("+ - * / % & | ^ < <= > >= == !=".split())
_SHIFTS = frozenset({"<<", ">>"})
# Intrinsics whose arguments are all converted to one type.
_COMMON_ARGUMENTS = frozenset(
    "min max clamp lerp pow step smoothstep fmod atan2 mad ldexp reflect dot mul distance".split()
)
_RECURSION_LIMIT = 10000


def _operator(node):
    return str(getattr(node, "operator", None) or node.op)


def _half(value):
    return CastNode("float16_t", value)


def _unsigned(value):
    """The literal expression ``value`` as a ``uint``."""
    if type(value) is int and value >= 0:
        return IntegerLiteral(value, "u")
    return CastNode("uint", value)


def _shifts_a_literal(value):
    """Whether the tree ``value`` has a literal without a type that something else than a literal shifts."""
    pending, seen = [value], set()
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple)):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.values())
        elif is_node(node) and id(node) not in seen:
            seen.add(id(node))
            if (
                isinstance(node, BinaryOpNode)
                and _operator(node) in _SHIFTS
                and is_untyped_literal(node.left)
                and not is_untyped_literal(node.right, suffixes=True)
            ):
                return True
            pending.extend(item for _name, item in fields(node))
    return False


def _wrapped(value, bits, signed):
    value %= 1 << bits
    return value - (1 << bits) if signed and value >> (bits - 1) else value


class _NarrowOperands(ProgramTypes):
    def __init__(self, ast):
        super().__init__(ast)
        for struct in ast.structs or []:
            if not getattr(struct, "is_forward_declaration", False):
                self.structs[getattr(struct, "name", None)] = struct
        for function in ast.functions or []:
            self.functions.setdefault(function.name, []).append(function)
        self.name_enumerators()
        self.visited = {}

    # The walk -------------------------------------------------------------------------------------------------
    def run(self):
        for block in getattr(self.ast, "cbuffers", None) or []:
            self.walk(block.members or [], ChainMap(self.globals))
        for variables in ("global_variables", "global_vars"):
            self.walk(getattr(self.ast, variables, None) or [], ChainMap(self.globals))
        for struct in list(self.structs.values()):
            for method in getattr(struct, "methods", None) or []:
                if isinstance(method, FunctionNode):
                    self.function(method, struct.name)
        for functions in list(self.functions.values()):
            for function in functions:
                owner = str(function.name).rpartition("::")[0]
                self.function(function, owner)

    def function(self, function, owner):
        members = {}
        for struct in self.lineage(owner) if owner else ():
            members.setdefault("this", (struct.name, ()))
            for member in struct.members or []:
                if isinstance(member, VariableNode):
                    found = self.declared(member.vtype, member.array_sizes)
                    members.setdefault(member.name, found)
        scope = ChainMap({}, members, self.globals)
        self.walk(function.params or [], scope)
        self.walk(function.body, scope)

    def walk(self, value, scope):
        """Convert the operands under ``value``; its declarations are added to ``scope``."""
        if isinstance(value, (list, tuple)):
            for item in value:
                self.walk(item, scope)
            return
        if not is_node(value) or id(value) in self.visited:
            return
        # The node is kept, so its id is not used again.
        self.visited[id(value)] = value
        inner = scope if isinstance(value, VariableNode) else scope.new_child()
        for _name, item in fields(value):
            self.walk(item, inner)
        if isinstance(value, VariableNode):
            if isinstance(value.name, str):
                scope[value.name] = self.declared(value.vtype, value.array_sizes)
        elif isinstance(value, BinaryOpNode):
            self.binary(value, scope)
        elif isinstance(value, TernaryOpNode):
            self.common(value, ("true_expr", "false_expr"), scope)
        elif isinstance(value, AssignmentNode):
            self.assignment(value, scope)
        elif isinstance(value, FunctionCallNode):
            self.call(value, scope)

    # Conversions ----------------------------------------------------------------------------------------------
    def element(self, node, scope):
        """The component type of ``node``, or ``None`` when it is not a number or its type is not known."""
        shape = numeric_shape(self.types.value(node, scope))
        return None if shape is None else self.scalar(shape[0])

    @staticmethod
    def scalar(name):
        return "float16_t" if name == "half" else name

    def binary(self, node, scope):
        operator = _operator(node)
        if operator in _COMMON_TYPE:
            self.common(node, ("left", "right"), scope)
        elif operator in _SHIFTS:
            if is_untyped_literal(node.left):
                if self.element(node.right, scope) == "uint":
                    node.left = _unsigned(node.left)
                return
            shifted = self.element(node.left, scope)
            if shifted in _NARROW and self.element(node.right, scope) in _INTEGERS:
                node.right = self.converted(node.right, shifted, scope)

    def assignment(self, node, scope):
        """``h *= 0.1`` multiplies by the half; the left side stays as it is."""
        operator = _operator(node)
        if operator[:-1] in _COMMON_TYPE and operator[-1:] == "=":
            target = self.element(node.left, scope)
            if target in _NARROW and is_untyped_literal(node.right):
                if self.element(node.right, scope) != "float" or target == "float16_t":
                    node.right = self.converted(node.right, target, scope)

    def common(self, node, names, scope):
        """Convert the operands in the fields ``names`` of ``node`` to the type that HLSL gives them together."""
        operands = [getattr(node, name) for name in names]
        for name, operand in zip(names, self.together(operands, scope)):
            setattr(node, name, operand)

    def together(self, operands, scope, every=False):
        """``operands`` with casts to their common component type where CrossGL would choose another one.

        ``every`` writes the cast of each operand of another type, as the arguments of a call need it.
        """
        elements = [self.element(operand, scope) for operand in operands]
        if None in elements or not _NARROW.intersection(elements):
            return operands
        common = self.common_element(operands, elements)
        if common is None:
            return operands
        suffixed = any(
            is_untyped_literal(operand, suffixes=True) for operand in operands
        )
        integers = {element[0] for element in elements if element in _INTEGERS}
        # An integer beside a half is rounded to a half before the operation.
        mixed = len(integers) > 1 if common in _INTEGERS else common == "float16_t"
        return [
            (
                self.converted(operand, common, scope)
                if element != common
                and (every or is_untyped_literal(operand) or suffixed or mixed)
                else operand
            )
            for operand, element in zip(operands, elements)
        ]

    def common_element(self, operands, elements):
        """The component type in which HLSL computes an operation on ``operands``."""
        typed = [
            element
            for operand, element in zip(operands, elements)
            if not is_untyped_literal(operand)
        ]
        if not typed:
            return None
        if "float" in elements and not {"float16_t", "float", "double"} & set(typed):
            # A floating literal beside integers computes in ``float``.
            return "float"
        for floating in ("double", "float", "float16_t"):
            if floating in typed:
                return floating
        if any(element not in _INTEGERS for element in typed if element != "bool"):
            return None
        bits = max(_INTEGERS.get(element, 0) for element in typed)
        unsigned = any(element[0] == "u" for element in typed)
        return ("uint" if unsigned else "int") + ("16_t" if bits == 16 else "")

    def converted(self, operand, element, scope):
        """``operand`` cast to the component type ``element``, a literal with the value that the type gives it."""
        if type(operand) is int and element in _INTEGERS:
            operand = _wrapped(operand, _INTEGERS[element], element[0] == "i")
        _scalar, dims = numeric_shape(self.types.value(operand, scope))
        return CastNode(numeric_type(element, dims), operand)

    # Calls ----------------------------------------------------------------------------------------------------
    def call(self, node, scope):
        if isinstance(node.name, MemberAccessNode):
            self.store(node, scope)
        elif (
            isinstance(node.name, str)
            and node.name in _COMMON_ARGUMENTS
            and node.name not in self.functions
        ):
            node.args = self.together(list(node.args), scope, every=True)
        elif node.name == "saturate" and node.name not in self.functions:
            if len(node.args) == 1 and self.element(node.args[0], scope) == "float16_t":
                node.name = "clamp"
                node.args = [*node.args, _half(0.0), _half(1.0)]

    def store(self, node, scope):
        """Name the type of ``b.Store(address, value)`` when the value has 16-bit components."""
        callee = node.name
        if callee.member != "Store" or len(node.args) != 2:
            return
        owner = self.types.value(callee.object, scope)
        if not str(owner).endswith("ByteAddressBuffer"):
            return
        value = self.types.value(node.args[1], scope)
        shape = numeric_shape(value)
        if shape is not None and self.scalar(shape[0]) in _NARROW:
            callee.member = f"Store<{numeric_type(self.scalar(shape[0]), shape[1])}>"


def convert_narrow_operands(ast):
    """Write the conversions of 16-bit operands and shifted literals in ``ast`` as casts, in place."""
    if not any(
        _NARROW_NAME.search(text) for text in strings(ast)
    ) and not _shifts_a_literal(ast):
        return
    limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(limit, _RECURSION_LIMIT))
        _NarrowOperands(ast).run()
    finally:
        sys.setrecursionlimit(limit)
