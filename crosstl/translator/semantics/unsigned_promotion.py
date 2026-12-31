"""Promotion of 8- and 16-bit integers to ``int``, written out for the targets that compute them in another type.

C, C++, MSL, CUDA, HIP and OpenCL C compute ``uchar t; t - 5`` in ``int`` (C++ [conv.prom]), so a ``t`` of 3 gives -2.
The Metal and DirectX generators hold an 8-bit integer in a ``uint``, as WGSL and SPIR-V output hold an element of a
buffer, and ``uint`` arithmetic gives 4294967294. OpenCL C, Rust and Mojo output computes in the type of the operands
and gives 254. :func:`promote_unsigned_operands` converts such an operand to ``int`` where the result depends on it.

A ``uint`` that holds a small unsigned number is as good as an ``int`` in an operation whose operands and result are
not negative, so Metal and DirectX output keeps ``t + 1`` and ``(t & 15) << 4``. The result of such an operation is
marked, because an operation around it can depend on the type: ``(t + 1) - 5``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import INT32, call_name, iter_functions, type_from_node
from .narrow import PROMOTING_SOURCES, mentions_narrow
from .narrow_generic_calls import explicit_call_parts
from .rewrite import call, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["promote_in_generic_copies", "promote_unsigned_operands"]

# Targets that hold a small unsigned number in a ``uint``, and those that compute in the type of the operands.
_CARRYING_TARGETS = frozenset({"metal", "directx", "wgsl", "vulkan"})
_COMPUTING_TARGETS = frozenset({"opencl", "rust", "mojo"})
# Sources that leave the type of two narrow operands narrow, and widen one that meets an ``int``.
_WIDENING_SOURCES = frozenset({"directx", "opengl", "slang"})
_COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
# Operations on numbers that are not negative whose result is not negative either.
_CLOSED = frozenset({"+", "*", "/", "%", "&", "|", "^"})
_OPERATORS = _COMPARISONS | _CLOSED | {"-"}
_SHIFTS = frozenset({"<<", ">>"})
# Functions whose result is one of their operands.
_CHOICES = frozenset({"min", "max", "clamp", "min3", "max3", "median3"})
_CARRIED = "cgl_carried_unsigned"
# The source language of a program that this pass has seen, for the copies of generic functions made later.
_SOURCE = "cgl_promotes_from"


def _literal_value(expr):
    value = getattr(expr, "value", None)
    return value if isinstance(expr, A.LiteralNode) and type(value) is int else None


class _Promotion(ScopedWalker):
    def __init__(self, program, source, target):
        super().__init__(program)
        self.promotes = source in PROMOTING_SOURCES
        self.adopts_literals = source == "directx"
        self.carries = target in _CARRYING_TARGETS
        self.generics = {
            function.name: function
            for function in iter_functions(program)
            if function.generic_params
        }

    def visit(self, node):
        if isinstance(node, A.BinaryOpNode):
            if node.op in _OPERATORS:
                self.operation(node)
            elif node.op in _SHIFTS and self.promotes:
                self.shift(node)
        elif isinstance(node, A.UnaryOpNode):
            if node.op in ("-", "~") and self.promotes:
                self.convert(node, "operand")
        elif isinstance(node, A.TernaryOpNode):
            self.selection(node)
        elif isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            if name in _CHOICES and name not in self.scope.functions:
                self.choice(node)
        elif isinstance(node, A.AssignmentNode):
            # Every other compound assignment gives the same low bits whatever the sign of the value's type is.
            if node.operator in ("/=", "%=") and self.is_signed(
                self.scope.infer(node.target)
            ):
                self.convert(node, "value")

    def operation(self, node):
        left, right = self.infer(node.left), self.infer(node.right)
        if not (self.is_integer(left) and self.is_integer(right)):
            return
        if not self.promotes:
            if self.is_narrow(left) and self.is_narrow(right):
                return
            literals = (_literal_value(node.left), _literal_value(node.right))
            if self.adopts_literals and literals != (None, None):
                return
        if (
            self.carries
            and (node.op in _CLOSED or node.op in _COMPARISONS)
            and self.is_not_negative(node.left)
            and self.is_not_negative(node.right)
        ):
            if node.op in _CLOSED:
                node.annotations[_CARRIED] = True
            return
        self.convert(node, "left")
        self.convert(node, "right")

    def shift(self, node):
        value = self.infer(node.left)
        if not self.is_integer(value):
            return
        count = _literal_value(node.right)
        if self.carries and self.is_carried(node.left):
            if node.op == ">>" or (
                count is not None
                and self.is_narrow(value)
                and value.bits + count < INT32.bits
            ):
                node.annotations[_CARRIED] = True
                return
        self.convert(node, "left")

    def selection(self, node):
        first = self.infer(node.true_expr)
        second = self.infer(node.false_expr)
        if not (self.is_integer(first) and self.is_integer(second)):
            return
        carried = self.is_carried(node.true_expr), self.is_carried(node.false_expr)
        if self.is_not_negative(node.true_expr) and self.is_not_negative(
            node.false_expr
        ):
            if any(carried):
                node.annotations[_CARRIED] = True
        elif any(carried):
            self.convert(node, "true_expr")
            self.convert(node, "false_expr")

    def choice(self, node):
        """``min(a, b)`` of small numbers: the target compares them, and gives one back, in the type it holds them in."""
        operands = node.arguments or []
        types = [self.infer(operand) for operand in operands]
        if not all(map(self.is_integer, types)):
            return
        if not self.promotes and (
            all(map(self.is_narrow, types))
            or self.adopts_literals
            and any(_literal_value(operand) is not None for operand in operands)
        ):
            return
        if all(map(self.is_not_negative, operands)):
            if any(map(self.is_carried, operands)):
                node.annotations[_CARRIED] = True
        elif len(set(types)) > 1:
            for index in range(len(operands)):
                self.convert(node, "arguments", index)

    # Types ------------------------------------------------------------------------------------------------------
    def infer(self, expr):
        """The type of ``expr``. A call of ``T pick(T a, T b)`` has the type of the arguments given for ``T``."""
        value = self.scope.infer(expr)
        if value is not None or not isinstance(expr, A.FunctionCallNode):
            return value
        name, explicit = explicit_call_parts(expr)
        function = self.generics.get(name)
        if function is None:
            return None
        result = str(getattr(function.return_type, "name", ""))
        names = [parameter.name for parameter in function.generic_params]
        if result not in names:
            return None
        if names.index(result) < len(explicit):
            return type_from_node(explicit[names.index(result)])
        for parameter, argument in zip(function.parameters or [], expr.arguments or []):
            if str(getattr(parameter.param_type, "name", "")) == result:
                if self.is_carried(argument):
                    expr.annotations[_CARRIED] = True
                return self.infer(argument)
        return None

    @staticmethod
    def is_integer(value) -> bool:
        """Whether ``value`` is the type of a scalar that is computed in ``int``."""
        return (
            value is not None
            and value.lanes == 1
            and (value == INT32 or (value.kind in "iu" and value.bits < 32))
        )

    @staticmethod
    def is_narrow(value) -> bool:
        return value.bits < 32

    def is_signed(self, value) -> bool:
        return self.is_integer(value) and value.kind == "i"

    def is_carried(self, expr) -> bool:
        """Whether the target holds ``expr``, an ``int`` or a number that becomes one, in an unsigned type."""
        if isinstance(expr, A.ASTNode) and expr.annotations.get(_CARRIED):
            return True
        value = self.infer(expr)
        return self.is_integer(value) and value.kind == "u"

    def is_not_negative(self, expr) -> bool:
        value = _literal_value(expr)
        return value >= 0 if value is not None else self.is_carried(expr)

    def convert(self, node, field, index=None):
        expr = get_child(node, field, index)
        value = self.infer(expr)
        needed = self.is_carried(expr) or (
            not self.carries and self.is_integer(value) and self.is_narrow(value)
        )
        if needed:
            converted = call("int", [expr])
            converted.source_location = getattr(expr, "source_location", None)
            set_child(node, field, index, converted)


def promote_unsigned_operands(program, source, target) -> None:
    """Convert the 8- and 16-bit operands of ``program`` that ``target`` would compute in another type than ``int``."""
    source = str(source or "")
    if not isinstance(program, A.ShaderNode) or (
        source not in PROMOTING_SOURCES and source not in _WIDENING_SOURCES
    ):
        return
    if (
        target in _CARRYING_TARGETS or target in _COMPUTING_TARGETS
    ) and mentions_narrow(program):
        program.annotations[_SOURCE] = source
        _Promotion(program, source, target).run_program()


def promote_in_generic_copies(program, functions, target) -> None:
    """Do the same in ``functions``, copies of generic functions of ``program`` with the types of their calls.

    The operand ``x`` of ``x - T(5)`` has no type before a copy says what ``T`` is.
    """
    source = (getattr(program, "annotations", None) or {}).get(_SOURCE)
    if source is None:
        return
    promotion = None
    for function in functions:
        if getattr(function, "_generic_source_name", None) is not None:
            promotion = promotion or _Promotion(program, source, target)
            promotion.run(function, None)
