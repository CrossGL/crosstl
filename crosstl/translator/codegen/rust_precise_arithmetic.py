"""Precise floating-point arithmetic in Rust output.

rust-gpu writes ``a * b`` as an ``OpFMul`` without the ``NoContraction`` decoration, so a Vulkan driver may contract
the multiply with an addition or reassociate it, which CrossGL's ``precise`` forbids (GLSL 4.60 section 4.9 "The
Precise Qualifier"; SPIR-V specification, "NoContraction"). rust-gpu's inline assembly can write the decorated
instruction, so each addition, subtraction, multiplication and division of a precisely evaluated function becomes a call
of a small function that holds one. A macro writes these functions::

    cgl_precise_function!(__cgl_precise_mul_f64, "OpFMul", f64);

:func:`lower_rust_precise_arithmetic` rewrites the operators of ``float`` and ``double`` scalars and vectors on the
CrossGL program and drops the ``precise`` marks of the functions it completed.
:func:`crosstl.translator.codegen.precise_evaluation.refuse_precise_evaluation` then refuses the functions that keep
theirs: those with a matrix, ``half``, ``%``, ``++`` or ``--`` operation, or an operand of unknown type.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..semantics.hub_types import HubType
from ..semantics.rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    set_child,
)
from ..semantics.scoped_walk import ScopedWalker
from .ast_walk import walk_ast_values
from .precise_evaluation import function_evaluates_precisely

__all__ = ["lower_rust_precise_arithmetic", "rust_precise_function"]

# The operators, with the name and the SPIR-V instruction of the function each becomes.
_OPERATIONS = {
    "+": ("add", "OpFAdd"),
    "-": ("sub", "OpFSub"),
    "*": ("mul", "OpFMul"),
    "/": ("div", "OpFDiv"),
}
_ARITHMETIC = frozenset({*_OPERATIONS, "%"})
_SCALARS = {32: ("float", "f32"), 64: ("double", "f64")}
_ANNOTATION = "rust_precise_instruction"
_FIRST = "rust_precise_first_function"


def _type_node(value):
    scalar = A.PrimitiveType(_SCALARS[value.bits][0])
    return scalar if value.lanes == 1 else A.VectorType(scalar, value.lanes)


def _constructor(value):
    if value.lanes == 1:
        return _SCALARS[value.bits][0]
    return f"{'d' if value.bits == 64 else ''}vec{value.lanes}"


class _PreciseArithmetic(ScopedWalker):
    """Rewrites the operators of one precisely evaluated function after another."""

    def __init__(self, program):
        super().__init__(program)
        self.functions = {}
        self.complete = True

    def run(self, function, stage):
        if not function_evaluates_precisely(function):
            return
        self.complete = True
        super().run(function, stage)
        if self.complete:
            _drop_marks(function)

    def _walk(self, node):
        if isinstance(node, A.VariableNode) and node.initial_value is not None:
            super()._walk(node.initial_value)
            self.replace_operators(node)
            self.scope.declare(node.name, node.var_type)
            return
        super()._walk(node)

    def visit(self, node):
        self.replace_operators(node)
        if isinstance(node, A.UnaryOpNode) and node.operator[:2] in ("++", "--"):
            value = self.scope.infer(node.operand)
            if value is None or value.kind == "f":
                self.complete = False
        if (
            isinstance(node, A.AssignmentNode)
            and node.operator[:-1] in _ARITHMETIC
            and node.operator.endswith("=")
        ):
            value = self.operation(node.operator[:-1], node.target, node.value)
            if value is not None and is_pure(node.target):
                value.arguments[0] = clone(value.arguments[0])
                set_child(node, "value", None, value)
                node.operator = "="
            elif value is not None:
                self.complete = False

    def replace_operators(self, node):
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            if isinstance(child, A.BinaryOpNode) and child.operator in _ARITHMETIC:
                value = self.operation(child.operator, child.left, child.right)
                if value is not None:
                    set_child(node, *slot, value)

    def operation(self, operator, left, right):
        """The call that computes ``left operator right``, or ``None`` when no floating-point operation is written."""
        types = [self.scope.infer(operand) for operand in (left, right)]
        if None in types:
            self.complete = False
            return None
        if not any(value.kind == "f" for value in types):
            return None
        bits = max(value.bits for value in types if value.kind == "f")
        if bits not in _SCALARS or operator not in _OPERATIONS:
            self.complete = False
            return None
        result = HubType("f", bits, max(value.lanes for value in types))
        operands = [
            self.converted(operand, value, result)
            for operand, value in zip((left, right), types)
        ]
        node = call(self.function(operator, result).name, operands)
        node.annotations["cgl_rule_type"] = result
        return node

    @staticmethod
    def converted(operand, value, result):
        literal = isinstance(operand, A.LiteralNode) and value.kind == "f"
        if value == result or (literal and result.lanes == 1):
            return operand
        return call(_constructor(result), [operand])

    def function(self, operator, value):
        name, instruction = _OPERATIONS[operator]
        suffix = _SCALARS[value.bits][1] + (
            f"x{value.lanes}" if value.lanes > 1 else ""
        )
        name = f"__cgl_precise_{name}_{suffix}"
        if name not in self.functions:
            parameters = [
                A.ParameterNode(parameter, _type_node(value))
                for parameter in ("left", "right")
            ]
            result = A.BinaryOpNode(
                A.IdentifierNode("left"), operator, A.IdentifierNode("right")
            )
            body = A.BlockNode([A.ReturnNode(result)])
            function = A.FunctionNode(name, _type_node(value), parameters, body)
            function.annotations = {_ANNOTATION: instruction}
            self.functions[name] = function
        return self.functions[name]


def _drop_marks(function):
    for node in walk_ast_values(function):
        for field in ("qualifiers", "attributes"):
            values = getattr(node, field, None)
            if isinstance(values, list):
                setattr(
                    node,
                    field,
                    [
                        value
                        for value in values
                        if str(getattr(value, "name", value)).lower() != "precise"
                    ],
                )


def lower_rust_precise_arithmetic(program):
    """``program``, or a copy whose precisely evaluated functions call the decorated instructions."""
    functions = [
        node for node in walk_ast_values(program) if isinstance(node, A.FunctionNode)
    ]
    if not any(function_evaluates_precisely(function) for function in functions):
        return program
    program = copy.deepcopy(program)
    walker = _PreciseArithmetic(program)
    walker.run_program()
    functions = list(walker.functions.values())
    if functions:
        functions[0].annotations[_FIRST] = True
        program.functions[0:0] = functions
    return program


# Written before the first function of :func:`lower_rust_precise_arithmetic`.
_MACRO = """macro_rules! cgl_precise_function {
    ($name:ident, $instruction:literal, $value:ty) => {
        #[inline(always)]
        fn $name(left: $value, right: $value) -> $value {
            let mut result = left;
            unsafe {
                asm!(
                    "OpDecorate %value NoContraction",
                    "%left = OpLoad _ {left}",
                    "%right = OpLoad _ {right}",
                    concat!("%value = ", $instruction, " typeof*{result} %left %right"),
                    "OpStore {result} %value",
                    left = in(reg) &left,
                    right = in(reg) &right,
                    result = in(reg) &mut result,
                );
            }
            result
        }
    };
}
"""


def rust_precise_function(codegen, function):
    """The Rust text of a function of :func:`lower_rust_precise_arithmetic`, or ``None`` for any other function."""
    annotations = getattr(function, "annotations", None) or {}
    instruction = annotations.get(_ANNOTATION)
    if instruction is None:
        return None
    value = codegen.map_type(codegen.convert_type_node_to_string(function.return_type))
    macro = _MACRO if annotations.get(_FIRST) else ""
    return f'{macro}cgl_precise_function!({function.name}, "{instruction}", {value});\n'
