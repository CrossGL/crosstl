"""``1.0 / 0.0``, ``1e40`` and other constants that are infinite or no number, for WGSL.

GLSL, HLSL, Metal and C++ compute such a constant by the rules of IEEE 754, and shaders use ``const float INF = 1.0 /
0.0;`` as the farthest distance. In WGSL a const-expression whose value is not finite is an error (section 15.7.2),
and so is a module-scope constant whose initializer is not a const-expression.

:func:`write_non_finite_constants` turns such an operation into the bits of its value, ``uintBitsToFloat(0x7f800000u)``,
which the generator reads at run time (:mod:`~crosstl.translator.codegen.wgsl_non_finite_constants`). The value of a
module-scope constant that holds one is written where the constant is used; an array becomes a variable.
"""

from __future__ import annotations

import math
import struct

from .. import ast as A
from .constant_walk import ConstantWalker, constant_initializer
from .hub_types import FLOAT32, call_name, type_from_node
from .rewrite import call as make_call
from .rewrite import child_slot_list, clone, get_child, iter_subtree_nodes, set_child

__all__ = [
    "FLOAT_BIT_CASTS",
    "float_from_bits",
    "is_non_finite_call",
    "write_non_finite_constants",
]

_TARGETS = frozenset({"wgsl", "webgpu"})
FLOAT_BIT_CASTS = frozenset({"uintBitsToFloat", "intBitsToFloat", "asfloat"})
_EXPONENT = 0x7F800000


def _binary32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _quotient(left, right):
    if right:
        return left / right
    if not left or math.isnan(left):
        return math.nan
    return math.copysign(math.inf, left) * math.copysign(1.0, right)


_OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": _quotient,
}


def float_from_bits(bits):
    """The binary32 value formed at run time from a constant bit pattern."""
    literal = A.LiteralNode(bits, A.PrimitiveType("uint"))
    return make_call("uintBitsToFloat", [literal])


def _constant_bits(node):
    """The bits that ``node``, a bit cast of a literal to ``float``, gives the value, else ``None``."""
    if (
        not isinstance(node, A.FunctionCallNode)
        or call_name(node) not in FLOAT_BIT_CASTS
    ):
        return None
    argument, *more = node.arguments or [None]
    if more or not isinstance(argument, A.LiteralNode):
        return None
    try:
        return int(str(argument.value).rstrip("uU"), 0) & 0xFFFFFFFF
    except ValueError:
        return None


def _is_float(node):
    """Whether ``node`` is a literal of type ``float``, which holds an infinity when it is written as ``1e40``."""
    return (
        isinstance(node, A.LiteralNode) and type_from_node(node.literal_type) == FLOAT32
    )


def is_non_finite_call(node):
    """Whether ``node`` is a bit cast of a constant whose value is infinite or no number."""
    bits = _constant_bits(node)
    return bits is not None and bits & _EXPONENT == _EXPONENT


class _Writer(ConstantWalker):
    def __init__(self, program):
        super().__init__(program)
        # The initializers of module constants that are written where the constant is used, by name.
        self.inlined = {}
        self.module_types = {
            constant.name: self.scope.lookup(constant.name)
            for constant in self.module_constants
        }

    def settle(self, name):
        waits = name in self._waiting
        super().settle(name)
        if not waits:
            return
        constant = next(c for c in self.module_constants if c.name == name)
        value = constant_initializer(constant)
        nodes = list(iter_subtree_nodes(value))
        if not any(map(is_non_finite_call, nodes)):
            return
        reads = any(
            isinstance(node, A.IdentifierNode) and node.name in self.module_types
            for node in nodes
        )
        if reads or isinstance(self.module_types[name], A.ArrayType):
            self.assign_at_run_time(constant)
        else:
            self.inlined[name] = value
            self.drop(constant)

    def drop(self, constant):
        for field in ("constants", "global_variables"):
            declarations = getattr(self.program, field, None) or []
            declarations[:] = [d for d in declarations if d is not constant]

    def assign_at_run_time(self, constant):
        """A variable, which :func:`lower_runtime_global_initializers` assigns in the entry points."""
        self.drop(constant)
        variable = A.VariableNode(
            constant.name,
            self.module_types[constant.name],
            initial_value=constant_initializer(constant),
        )
        self.program.global_variables.append(variable)

    def constant_value(self, declared, value):
        return value if type_from_node(declared) == FLOAT32 else None

    def value(self, node):
        """The value of an expression of numbers, else ``None``."""
        if isinstance(node, A.LiteralNode):
            if isinstance(node.value, bool):
                return None
            try:
                return _binary32(float(str(node.value).rstrip("fFuU")))
            except ValueError:
                return None
        if isinstance(node, A.IdentifierNode):
            return self.named(node)
        if isinstance(node, A.UnaryOpNode) and node.op == "-":
            operand = self.value(node.operand)
            return None if operand is None else -operand
        bits = _constant_bits(node)
        if bits is not None:
            return struct.unpack("<f", struct.pack("<I", bits))[0]
        return self.computed(node)

    def computed(self, node):
        if not isinstance(node, A.BinaryOpNode) or node.op not in _OPERATIONS:
            return None
        if self.scope.infer(node) != FLOAT32:
            return None
        left = self.value(node.left)
        right = self.value(node.right) if left is not None else None
        return None if right is None else _binary32(_OPERATIONS[node.op](left, right))

    def written(self, node):
        """What stands for the constant expression ``node`` in the output, else ``None``."""
        if isinstance(node, A.IdentifierNode):
            value = self.inlined.get(node.name)
            if value is None or self.scope.lookup(node.name) is not (
                self.module_types[node.name]
            ):
                return None
            return clone(value)
        number = self.computed(node) if not _is_float(node) else self.value(node)
        if number is None or math.isfinite(number):
            return None
        bits = struct.unpack("<I", struct.pack("<f", number))[0]
        return float_from_bits(bits)

    def visit(self, node):
        for field, key in child_slot_list(node):
            made = self.written(get_child(node, field, key))
            if made is not None:
                set_child(node, field, key, made)
                self.changed += 1

    visit_declaration = visit


def write_non_finite_constants(program, target) -> int:
    """Write constants that are not finite as bits read at run time; returns how many places changed."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    writer = _Writer(program)
    writer.run_program()
    return writer.changed
