"""Floating literals that a ``double`` context reads, given the type ``double`` in the program itself.

An unsuffixed CrossGL floating literal denotes its exact decimal value, rounded once to the type its context
requires; ``0.1f`` is the binary32 value nearest 0.1 (``ast.FLOAT_LITERAL_SUFFIX``). The parser types both as
``float``, so C++ and OpenCL C output wrote ``0.1f`` for either, and ``x * 0.1`` with a ``double`` ``x`` multiplied by
0.100000001490116. :func:`type_double_literals` gives an unsuffixed literal the type ``double`` where it is

- the initializer of a ``double`` variable, a value assigned to one, or an element of a ``double`` array;
- the operand of an arithmetic operator or a comparison whose other operand is a ``double``;
- a returned value, an argument of a function or a member of a structure declared ``double``;
- an argument of a ``double``, ``dvecN`` or ``dmatN`` constructor or cast, or of a built-in function that has a
  ``double`` among its other arguments;

also under a unary ``-`` or ``+``, and in an arm of ``?:`` when the conditional is in such a place. Arithmetic on
literals alone, as in ``1.0 / 3.0``, has no ``double`` operand and stays ``float`` arithmetic. A suffixed literal
keeps its binary32 value, which converts to ``double`` exactly.

HLSL output writes no suffixes, and HLSL reads an unsuffixed literal beside a ``double`` as a ``double``.
:func:`round_suffixed_double_literals` gives a suffixed literal in those same places the digits of its binary32 value.
"""

from __future__ import annotations

import contextlib
import math
import re
import struct as binary

from .. import ast as A
from .hub_types import (
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
    type_from_node,
)
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["DoubleLiterals", "round_suffixed_double_literals", "type_double_literals"]

_DOUBLE_CONSTRUCTOR = re.compile(
    r"double(?:[234](?:x[234])?)?|dvec[234]|dmat[234](?:x[234])?|f64(?:vec[234])?|vec[234]<(?:f64|double)>"
)
_OPERATORS = {"+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="}
_SIGNS = {"+", "-"}


def _is_double(value_type) -> bool:
    return value_type is not None and value_type.kind == "f" and value_type.bits == 64


def _holds_double(type_node) -> bool:
    """Whether ``type_node`` is ``double``, a vector or matrix of it, or an array of these."""
    while type_node is not None:
        if isinstance(type_node, A.MatrixType):
            type_node = type_node.element_type
            continue
        if _is_double(type_from_node(type_node)):
            return True
        type_node = element_type_node(type_node)
    return False


def _is_literal(expr) -> bool:
    if isinstance(expr, A.UnaryOpNode) and expr.op in _SIGNS:
        return _is_literal(expr.operand)
    return isinstance(expr, A.LiteralNode) and isinstance(expr.value, float)


class DoubleLiterals(ScopedWalker):
    def __init__(self, program):
        super().__init__(program)
        self.functions = {}
        for function in iter_functions(program):
            self.functions.setdefault(function.name, []).append(function)
        # ``iter_structs`` also gives the enumerations, which have variants instead of members.
        self.structs = {
            struct.name: struct
            for struct in iter_structs(program)
            if isinstance(struct, A.StructNode)
        }
        self.return_type = None

    def run_program(self):
        declared = [
            *(getattr(self.program, "constants", None) or []),
            *(getattr(self.program, "global_variables", None) or []),
        ]
        for stage in program_stages(self.program):
            declared.extend(getattr(stage, "local_variables", None) or [])
        for variable in declared:
            self.initializer(variable)
        super().run_program()

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        super().run(function, stage)

    def _walk(self, node):
        if isinstance(node, (list, tuple)):
            # A body built without a block node, as an embedder may pass to a generator.
            for statement in node:
                self._walk(statement)
            return
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.initializer(node)

    def initializer(self, variable):
        declared = getattr(variable, "const_type", None) or getattr(
            variable, "var_type", None
        )
        value = getattr(variable, "initial_value", None)
        if value is None:
            value = getattr(variable, "value", None)
        self.require(value, declared)

    def require(self, expr, type_node):
        """Type the literals of ``expr``, a value of the declared type ``type_node``."""
        if isinstance(expr, A.ArrayLiteralNode):
            struct = self.structs.get(str(getattr(type_node, "name", "")))
            if struct is not None:
                self.members(expr.elements, struct)
            elif _holds_double(type_node):
                for element in expr.elements:
                    self.require(element, type_node)
        elif _holds_double(type_node):
            self.widen(expr)

    def members(self, values, struct):
        for value, member in zip(values, struct.members or []):
            self.require(value, getattr(member, "member_type", None))

    def widen(self, expr):
        """Give ``expr`` the type ``double`` where it is an unsuffixed literal."""
        if isinstance(expr, A.UnaryOpNode) and expr.op in _SIGNS:
            self.widen(expr.operand)
        elif isinstance(expr, A.TernaryOpNode):
            arms = (expr.true_expr, expr.false_expr)
            if all(
                _is_literal(arm)
                or isinstance(arm, A.TernaryOpNode)
                or _is_double(self.scope.infer(arm))
                for arm in arms
            ):
                for arm in arms:
                    self.widen(arm)
        elif (
            isinstance(expr, A.LiteralNode)
            and isinstance(expr.value, float)
            and math.isfinite(expr.value)
            and getattr(expr.literal_type, "name", None) == "float"
        ):
            self.widen_literal(expr)

    def widen_literal(self, literal):
        if literal.get_annotation(A.FLOAT_LITERAL_SUFFIX) is None:
            literal.literal_type = A.PrimitiveType("double")

    def widen_beside_a_double(self, values):
        """Type the literals among ``values``, whose types an operation or overload brings to a common one."""
        if any(
            not _is_literal(value) and _is_double(self.scope.infer(value))
            for value in values
        ):
            for value in values:
                self.widen(value)

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode):
            if node.op in _OPERATORS:
                self.widen_beside_a_double((node.left, node.right))
        elif isinstance(node, A.TernaryOpNode):
            self.widen_beside_a_double((node.true_expr, node.false_expr))
        elif isinstance(node, A.AssignmentNode):
            if _is_double(self.scope.infer(node.target)):
                self.widen(node.value)
        elif isinstance(node, A.ReturnNode):
            self.require(getattr(node, "value", None), self.return_type)
        elif isinstance(node, A.CastNode):
            self.require(node.expression, node.target_type)
        elif isinstance(node, A.ConstructorNode):
            self.constructor(node)
        elif isinstance(node, A.FunctionCallNode):
            self.call(node)

    def constructor(self, node):
        type_node, arguments = node.constructor_type, node.arguments or []
        struct = self.structs.get(str(getattr(type_node, "name", "")))
        if struct is not None:
            self.members(arguments, struct)
            declared = {member.name: member for member in struct.members or []}
            for name, value in (getattr(node, "named_arguments", None) or {}).items():
                if name in declared:
                    self.require(value, declared[name].member_type)
            return
        for argument in arguments:
            self.require(argument, type_node)

    def call(self, node):
        name, arguments = call_name(node), node.arguments or []
        if name in self.structs:
            self.members(arguments, self.structs[name])
        elif name in self.functions:
            overloads = [
                [parameter_type(parameter) for parameter in function.parameters or []]
                for function in self.functions[name]
            ]
            overloads = [types for types in overloads if len(types) >= len(arguments)]
            for position, argument in enumerate(arguments):
                if overloads and all(
                    _holds_double(types[position]) for types in overloads
                ):
                    self.widen(argument)
        elif _DOUBLE_CONSTRUCTOR.fullmatch(name or ""):
            for argument in arguments:
                self.widen(argument)
        else:
            self.widen_beside_a_double(arguments)


def type_double_literals(program):
    """Give each unsuffixed floating literal of ``program`` that a ``double`` context reads the type ``double``."""
    DoubleLiterals(program).run_program()


def _may_round(expr):
    """Whether widening this operand could round a suffixed literal for HLSL."""
    while isinstance(expr, A.UnaryOpNode) and expr.op in _SIGNS:
        expr = expr.operand
    # A conditional can take its type from the surrounding operation.
    return isinstance(expr, A.TernaryOpNode) or (
        isinstance(expr, A.LiteralNode)
        and expr.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None
    )


class _SuffixedLiterals(DoubleLiterals):
    def widen_beside_a_double(self, values):
        if any(map(_may_round, values)):
            super().widen_beside_a_double(values)

    def widen_literal(self, literal):
        if literal.get_annotation(A.FLOAT_LITERAL_SUFFIX) is not None:
            with contextlib.suppress(OverflowError):
                literal.value = binary.unpack("<f", binary.pack("<f", literal.value))[0]


def round_suffixed_double_literals(program, target):
    """Give each suffixed literal that a ``double`` context reads in HLSL output its binary32 value."""
    if target == "directx":
        _SuffixedLiterals(program).run_program()
