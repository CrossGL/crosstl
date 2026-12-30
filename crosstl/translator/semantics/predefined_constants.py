"""Predefined constants of C and Metal, written as their values.

``<metal_limits>`` and C's ``<limits.h>`` and ``<float.h>`` define ``INT_MAX``, ``UCHAR_MAX``, ``FLT_DIG`` and the other
integer limits, and ``<metal_math>`` ``INFINITY``, ``FLT_MAX`` and ``M_PI_F``. CrossGL keeps the names. No target
declares the integer ones without a header, and every output refused a program that used one. WGSL and Slang declare
none of the names, and their output copied ``INFINITY`` and ``FLT_MAX``, which their compilers do not know; the other
generators write the floating-point ones themselves.

A name that the program declares itself keeps its meaning where that declaration is in scope.
"""

from __future__ import annotations

from .. import ast as A
from ..float_limit_constants import FLOAT_LIMIT_CONSTANTS, float_limit_constant
from ..standard_constants import STANDARD_MATH_CONSTANTS, standard_math_constant
from .constant_walk import ConstantWalker
from .rewrite import call, child_slot_list, get_child, set_child

__all__ = [
    "PREDEFINED_CONSTANT_NAMES",
    "lower_predefined_constants",
    "predefined_integer",
]

# The targets whose generator does not write the limits of ``float`` itself.
_LIMIT_TARGETS = frozenset({"slang", "wgsl", "cuda", "hip"})
# The targets whose generator does not write the mathematical constants of a type itself. CUDA and HIP declare ``M_PI``
# and not the ``M_PI_F`` of Metal and OpenCL C.
_VALUE_TARGETS = {
    "float": frozenset({"slang", "wgsl", "cuda", "hip", "mojo"}),
    "double": frozenset({"slang", "wgsl", "opencl", "rust", "mojo"}),
}
_INTEGERS = {
    "CHAR_BIT": ("int", 8),
    "SCHAR_MAX": ("int", 127),
    "SCHAR_MIN": ("int", -128),
    "CHAR_MAX": ("int", 127),
    "CHAR_MIN": ("int", -128),
    "UCHAR_MAX": ("int", 255),
    "SHRT_MAX": ("int", 32767),
    "SHRT_MIN": ("int", -32768),
    "USHRT_MAX": ("int", 65535),
    "INT_MAX": ("int", 2**31 - 1),
    "INT_MIN": ("int", -(2**31)),
    "UINT_MAX": ("uint", 2**32 - 1),
    "LONG_MAX": ("int64", 2**63 - 1),
    "LONG_MIN": ("int64", -(2**63)),
    "ULONG_MAX": ("uint64", 2**64 - 1),
    "FLT_DIG": ("int", 6),
    "FLT_MANT_DIG": ("int", 24),
    "FLT_MAX_EXP": ("int", 128),
    "FLT_MAX_10_EXP": ("int", 38),
    "FLT_MIN_EXP": ("int", -125),
    "FLT_MIN_10_EXP": ("int", -37),
    "FLT_RADIX": ("int", 2),
}
PREDEFINED_CONSTANT_NAMES = frozenset(_INTEGERS).union(
    STANDARD_MATH_CONSTANTS, FLOAT_LIMIT_CONSTANTS
)


def predefined_integer(name):
    """``(type, value)`` of the predefined integer constant ``name``, or ``None``."""
    return _INTEGERS.get(name) if isinstance(name, str) else None


def _literal(value, type_name):
    return A.LiteralNode(value, A.PrimitiveType(type_name))


def _value(name, target):
    """The expression that stands for the constant ``name``, or ``None``."""
    integer = predefined_integer(name)
    if integer is not None:
        type_name, value = integer
        if value >= 0:
            return _literal(value, type_name)
        # ``-2147483648`` is the negation of a literal that ``int`` does not hold.
        above = A.UnaryOpNode("-", _literal(-(value + 1), type_name))
        return A.BinaryOpNode(above, "-", _literal(1, type_name))
    constant = standard_math_constant(name)
    if constant is not None:
        kind = constant.scalar_type
        if target not in _VALUE_TARGETS[kind]:
            return None
        # WGSL has no ``double``. Its literals without a suffix have the precision of one (section 6.2.1).
        kind = "float" if target == "wgsl" else kind
        return _literal(float(constant.decimal), kind)
    if target not in _LIMIT_TARGETS:
        return None
    limit = float_limit_constant(name)
    if limit is not None:
        if limit.is_finite:
            return _literal(limit.value, "float")
        return call("asfloat", [_literal(limit.bits, "uint")])
    return None


def _slots(program):
    """``(node, field, key, child)`` of every node below ``program``."""
    stack, seen = [program], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            yield node, field, key, child
            stack.append(child)


class _ShadowedConstants(ConstantWalker):
    """Replace an ambiguous name only where no declaration of the value is visible."""

    def __init__(self, program, target, names):
        super().__init__(program)
        self.target = target
        self.names = names

    def visit_slots(self, node, slots):
        for field, key in slots:
            if isinstance(node, A.FunctionCallNode) and field == "function":
                continue
            child = get_child(node, field, key)
            if (
                isinstance(child, A.IdentifierNode)
                and child.name in self.names
                and not self.scope.is_declared(child.name)
            ):
                set_child(node, field, key, _value(child.name, self.target))


def lower_predefined_constants(program, target) -> None:
    """Write the predefined constants ``target``'s generator does not know as their values."""
    if not isinstance(program, A.ShaderNode):
        return
    declared, reserved, uses = set(), set(), []
    for node, field, key, child in _slots(program):
        if not isinstance(child, A.IdentifierNode):
            name = getattr(child, "name", None)
            if isinstance(name, str) and not isinstance(child, A.FunctionCallNode):
                declared.add(name)
                # A lexical value scope knows parameters, variables and fields. Keep other declarations,
                # such as an enumerator or a function name, reserved throughout the program.
                if not isinstance(
                    child, (A.ParameterNode, A.VariableNode, A.StructMemberNode)
                ):
                    reserved.add(name)
        elif not (isinstance(node, A.FunctionCallNode) and field == "function"):
            uses.append((node, field, key, child.name))
    for node, field, key, name in uses:
        if name not in declared:
            value = _value(name, target)
            if value is not None:
                set_child(node, field, key, value)
    shadowed = {
        name for name in declared - reserved if _value(name, target) is not None
    }
    if shadowed:
        _ShadowedConstants(program, target, shadowed).run_program()
