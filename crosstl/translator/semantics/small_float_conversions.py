"""Conversions to ``half`` and ``bfloat16`` that the HLSL, GLSL, SPIR-V, WGSL and Metal generators would round wrongly.

These targets round to binary16 and bfloat16 with helpers that take a ``float``. A ``double`` that becomes a ``float``
on the way is rounded twice: ``1.0 + 2^-11 + 2^-40`` lies just above the middle of two halves, but the nearest
``float`` is that middle, which then goes to the even half below. :func:`write_small_float_conversions` makes the
``float`` with ``cgl_odd_float`` instead. It cuts the bits that a ``float`` has no place for and sets the lowest bit
where any of them was one ("round to odd"). Rounding this ``float`` to at most 22 bits gives what rounding the
``double`` gives (Boldo and Melquiond, "Emulation of a FMA and correctly rounded sums: proved algorithms using rounding
to odd", IEEE Transactions on Computers 57(4), 2008).

``Pair pair = {x, 1.0f};`` with a ``half`` first member converts a ``float`` without a word. The generators round
values that they assign, but not the ones they place in a structure or an array, so the conversion is written out:
``{half(x), 1.0f}``.

Metal has both types and no ``double``. :mod:`.software_doubles` converts a ``double`` to ``half``, so only the
conversions to ``bfloat16`` are written for Metal.

A constant becomes the value it rounds to. A conversion whose types the pass cannot tell is left to the target.
"""

from __future__ import annotations

import math
import struct

from .. import ast as A
from ..codegen.bfloat_constants import bfloat16_constant_float, scalar_constant_value
from ..standard_constants import standard_math_constant
from .bfloat16 import bfloat16_type
from .builtin_definitions import parsed_function
from .double_constants import ARITHMETIC
from .hub_types import HubType, call_name, type_from_name, type_from_node
from .rewrite import call, clone, is_pure, set_child
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["write_small_float_conversions"]

_TARGETS = frozenset({"directx", "metal", "opengl", "vulkan", "wgsl"})
_DOUBLE = HubType("f", 64)
_NAME = "cgl_odd_float"
_SCALAR = f"""float {_NAME}(double x) {{
    uvec2 words = unpackDouble2x32(x);
    uint magnitude = words.y & 0x7fffffffu;
    uint bits = 0u;
    if (magnitude >= 0x7ff00000u) {{
        bits = magnitude == 0x7ff00000u && words.x == 0u ? 0x7f800000u : 0x7fc00000u;
    }} else if (magnitude >= 0x47f00000u) {{
        bits = 0x7f7fffffu;
    }} else if (magnitude >= 0x38100000u) {{
        bits = ((magnitude - 0x38000000u) << 3u) | (words.x >> 29u);
        if ((words.x & 0x1fffffffu) != 0u) {{
            bits = bits | 1u;
        }}
    }}
    return uintBitsToFloat(bits | (words.y & 0x80000000u));
}}"""


def write_small_float_conversions(program, target) -> None:
    """Write the conversions to 16-bit floats in ``program`` so that ``target`` rounds each of them once."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    walker = _Conversions(program, only_bfloat=target == "metal")
    walker.run_program()
    if walker.widths:
        program.functions[0:0] = walker.helpers()


class _SmallFloat:
    """``half`` or ``bfloat16``: the spelling of its vectors, and its value nearest a number."""

    def __init__(self, scalar, vector, nearest):
        self.scalar, self.vector, self.nearest = scalar, vector, nearest

    def spelling(self, lanes):
        return self.scalar if lanes == 1 else f"{self.vector}{lanes}"

    def rounded(self, value):
        """The value nearest ``value``, or ``None`` where that is not finite."""
        try:
            nearest = self.nearest(float(value))
        except (OverflowError, struct.error):
            return None
        return nearest if math.isfinite(nearest) else None


_HALF = _SmallFloat(
    "half", "f16vec", lambda value: struct.unpack("<e", struct.pack("<e", value))[0]
)
_BFLOAT = _SmallFloat("bfloat16", "bfloat16vec", bfloat16_constant_float)


def _small_float(type_value):
    """The 16-bit float type and the lanes that ``type_value`` denotes, or ``None``."""
    if type_value is None:
        return None
    if isinstance(type_value, HubType):
        hub = type_value
    elif isinstance(type_value, str):
        hub = type_from_name(type_value)
    else:
        hub = type_from_node(type_value)
    if hub is not None:
        return (_HALF, hub.lanes) if hub.scalar == HubType("f", 16) else None
    bfloat = bfloat16_type(type_value)
    return (_BFLOAT, bfloat.lanes) if bfloat is not None else None


class _Conversions(ScopedWalker):
    infers_locals = True

    def __init__(self, program, only_bfloat):
        super().__init__(program)
        self.only_bfloat = only_bfloat
        self.widths = set()
        self.return_type = None
        self.type_parameters = frozenset()
        self.structs = {
            item.name: item
            for item in getattr(program, "structs", None) or []
            if isinstance(item, A.StructNode)
        }
        self.functions = {}
        for function in getattr(program, "functions", None) or []:
            if isinstance(function, A.FunctionNode):
                self.functions.setdefault(function.name, []).append(function)

    def helpers(self):
        yield clone(parsed_function(_SCALAR))
        for width in sorted(self.widths - {1}):
            lanes = ", ".join(f"{_NAME}(x.{lane})" for lane in "xyzw"[:width])
            text = f"vec{width} {_NAME}{width}(dvec{width} x) {{ return vec{width}({lanes}); }}"
            yield clone(parsed_function(text))

    def run_program(self):
        for item in getattr(self.program, "constants", None) or []:
            self.store(item, "value", getattr(item, "const_type", None))
        for item in getattr(self.program, "global_variables", None) or []:
            if getattr(item, "initial_value", None) is not None:
                self.store(item, "initial_value", parameter_type(item))
        super().run_program()

    def run(self, function, stage):
        self.return_type = getattr(function, "return_type", None)
        self.type_parameters = {
            str(getattr(parameter, "name", parameter))
            for parameter in getattr(function, "generic_params", None) or []
        }
        super().run(function, stage)

    # The places of a conversion ----------------------------------------------------------------------------------
    def visit_declaration(self, node):
        self.store(node, "initial_value", node.var_type)

    def visit(self, node):
        if isinstance(node, A.ReturnNode):
            self.store(node, "value", self.return_type)
        elif isinstance(node, A.AssignmentNode):
            self.assignment(node)
        elif isinstance(node, A.CastNode):
            self.store(node, "expression", node.target_type)
        elif isinstance(node, A.ConstructorNode):
            self.arguments(node, node.constructor_type)
        elif isinstance(node, A.FunctionCallNode):
            self.call(node)

    def store(self, node, field, type_value):
        value = getattr(node, field, None)
        if value is not None:
            set_child(node, field, None, self.converted(value, type_value))

    def assignment(self, node):
        declared = self.scope.node_type(node.target) or self.scope.infer(node.target)
        operator = str(node.operator or "=")
        if operator == "=":
            self.store(node, "value", declared)
            return
        small = self.small_float(declared)
        if small is None or not self.is_double(node.value) or not is_pure(node.target):
            return
        # ``x += d`` computes in ``double``.
        lanes = small[1]
        place = call("double" if lanes == 1 else f"dvec{lanes}", [clone(node.target)])
        value = A.BinaryOpNode(place, operator[:-1], node.value)
        set_child(node, "value", None, self.odd(value, _DOUBLE.with_lanes(lanes)))
        node.operator = "="

    def call(self, node):
        name = call_name(node)
        arguments = node.arguments or []
        if name in self.structs:
            self.arguments(node, A.NamedType(name))
            return
        if name in self.type_parameters and len(arguments) == 1:
            # ``T(M_PI * 0.5)`` converts the constant once ``T`` is known, which takes a literal.
            value = self.double_constant(arguments[0])
            if value is not None and not isinstance(arguments[0], A.LiteralNode):
                arguments[0] = self.literal(value, arguments[0])
            return
        candidates = [
            function
            for function in self.functions.get(name, ())
            if len(function.parameters or []) == len(arguments)
        ]
        if len(candidates) == 1:
            types = [
                parameter_type(parameter) for parameter in candidates[0].parameters
            ]
        elif name not in self.functions and self.small_float(name) is not None:
            types = [name] * len(arguments)
        else:
            return
        arguments[:] = map(self.converted, arguments, types)

    def arguments(self, node, type_value):
        values = node.arguments or []
        values[:] = self.members(values, type_value)

    def members(self, values, type_value):
        """The values of a brace list or a structure's constructor, each as the type of its place."""
        struct_node = self.structs.get(str(getattr(type_value, "name", "")))
        if struct_node is not None:
            types = [getattr(m, "member_type", None) for m in struct_node.members or []]
            types += [None] * (len(values) - len(types))
        else:
            element = getattr(type_value, "element_type", None) or type_value
            types = [element] * len(values)
        return [self.placed(value, kind) for value, kind in zip(values, types)]

    # The conversion ----------------------------------------------------------------------------------------------
    def small_float(self, type_value):
        """The 16-bit float type of ``type_value`` that the target cannot round to itself, or ``None``."""
        small = _small_float(type_value)
        if small is not None and self.only_bfloat and small[0] is not _BFLOAT:
            return None
        return small

    def is_double(self, expr):
        value = self.scope.infer(expr)
        return value is not None and value.scalar == _DOUBLE

    def converted(self, expr, type_value):
        """``expr`` as a value that ``type_value``, where it is a 16-bit float, takes with one rounding."""
        if isinstance(expr, A.ArrayLiteralNode):
            expr.elements[:] = self.members(expr.elements, type_value)
            return expr
        small = self.small_float(type_value)
        if small is None or not self.is_double(expr):
            return expr
        constant = self.constant(expr, small[0])
        if constant is not None:
            return constant
        return self.odd(expr, self.scope.infer(expr))

    def placed(self, expr, type_value):
        """``expr`` as a value of ``type_value``, where it is a 16-bit float, with the conversion written out."""
        expr = self.converted(expr, type_value)
        small, value = self.small_float(type_value), self.scope.infer(expr)
        if (
            small is None
            or self.only_bfloat
            or value is None
            or _small_float(value) == (_HALF, value.lanes)
        ):
            return expr
        constant = self.constant(expr, small[0])
        if constant is not None:
            return constant
        conversion = call(small[0].spelling(value.lanes), [expr])
        conversion.source_location = getattr(expr, "source_location", None)
        return conversion

    def constant(self, expr, small):
        """A constant ``expr`` as a literal of its value in the type ``small``, or ``None``."""
        value = (
            self.double_constant(expr)
            if self.is_double(expr)
            else scalar_constant_value(expr, function_names=self.functions)
        )
        rounded = small.rounded(value) if value is not None else None
        if rounded is None:
            return None
        if rounded == value and isinstance(expr, A.LiteralNode):
            return expr
        return self.literal(rounded, expr)

    @staticmethod
    def literal(value, like):
        literal = A.LiteralNode(value, A.PrimitiveType("float"))
        literal.source_location = getattr(like, "source_location", None)
        return literal

    def double_constant(self, expr):
        """The value of ``expr``, a number or arithmetic on constants such as ``M_PI``, or ``None``."""
        if isinstance(expr, A.IdentifierNode) and self.is_double(expr):
            named = standard_math_constant(expr.name)
            if named is None or self.scope.is_declared(expr.name):
                return None
            return float(named.decimal)
        if isinstance(expr, A.BinaryOpNode) and expr.op in ARITHMETIC:
            left, right = map(self.double_constant, (expr.left, expr.right))
            if None in (left, right) or not self.is_double(expr):
                return None
            try:
                return ARITHMETIC[expr.op](float(left), float(right))
            except (OverflowError, ZeroDivisionError):
                return None
        if isinstance(expr, A.LiteralNode):
            return expr.value if isinstance(expr.value, (int, float)) else None
        if isinstance(expr, A.UnaryOpNode) and expr.op in ("+", "-"):
            value = self.double_constant(expr.operand)
            return -value if value is not None and expr.op == "-" else value
        if (
            isinstance(expr, A.FunctionCallNode)
            and call_name(expr) == "double"
            and "double" not in self.functions
            and len(expr.arguments or []) == 1
        ):
            (operand,) = expr.arguments
            if self.is_double(operand):
                return self.double_constant(operand)
            return scalar_constant_value(operand, function_names=self.functions)
        return None

    def odd(self, expr, value):
        name = _NAME if value.lanes == 1 else f"{_NAME}{value.lanes}"
        self.widths.add(value.lanes)
        self.scope.functions[name] = A.NamedType(
            "float" if value.lanes == 1 else f"vec{value.lanes}"
        )
        result = call(name, [expr])
        result.source_location = getattr(expr, "source_location", None)
        return result
