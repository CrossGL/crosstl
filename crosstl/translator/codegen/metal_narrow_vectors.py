"""Metal values of 8- and 16-bit integers and of vectors of them.

A CrossGL ``u16vec2`` is a ``ushort2`` in Metal, in memory and in expressions, and both languages agree on what an
operator gives: scalars of fewer than 32 bits are computed as ``int``, and vectors keep their component type and wrap at
its width (MSL section 2.2 and OpenCL C 6.3). What needs code of its own is that MSL has no implicit conversions between
vector types:

- A vector that meets another component type, in an operator, a conditional or an assignment, is converted. Vectors of
  different types below 32 bits meet in ``int``, as scalars do.
- ``x += y`` is written out as ``x = short2(int2(x) + y)`` where ``y`` has a wider type and the operator needs its bits.
"""

from ..ast import (
    ArrayAccessNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    UnaryOpNode,
)

__all__ = [
    "ARITHMETIC_COMPONENT_RANKS",
    "MetalNarrowVectorMixin",
    "NARROW_COMPONENTS",
    "common_component",
    "integer_literal_fits",
    "metal_wrapped_by",
]

NARROW_COMPONENTS = frozenset({"char", "uchar", "short", "ushort"})
# The component types that the usual arithmetic conversions of the source languages combine.
ARITHMETIC_COMPONENT_RANKS = {
    "bool": 0,
    **dict.fromkeys(NARROW_COMPONENTS, 1),
    "int": 2,
    "uint": 3,
    "half": 4,
    "float": 5,
}


def common_component(components):
    """The component type of an operation on values of ``components``, or ``None`` for none of them.

    Different types below ``int`` meet in ``int``, as in C and in CrossGL.
    """
    components = set(components)
    if len(components) < 2:
        return next(iter(components), None)
    common = max(components, key=ARITHMETIC_COMPONENT_RANKS.get)
    return common if ARITHMETIC_COMPONENT_RANKS[common] > 1 else "int"


def integer_literal_fits(expr, component):
    """Whether ``expr`` is an integer literal, with or without a sign, that the narrow type ``component`` holds."""
    if component not in NARROW_COMPONENTS:
        return False
    sign = 1
    while isinstance(expr, UnaryOpNode) and expr.operator in {"-", "+"}:
        sign = -sign if expr.operator == "-" else sign
        expr = expr.operand
    value = expr if isinstance(expr, int) else getattr(expr, "value", None)
    if (
        not isinstance(expr, (int, LiteralNode))
        or isinstance(value, bool)
        or not isinstance(value, int)
    ):
        return False
    bits = 8 if component.endswith("char") else 16
    unsigned = component.startswith("u")
    lowest = 0 if unsigned else -(1 << (bits - 1))
    return lowest <= sign * value < lowest + (1 << bits)


def metal_wrapped_by(rendered, callee):
    """Whether ``rendered`` is exactly one call of ``callee``."""
    prefix = f"{callee}("
    if not rendered.startswith(prefix) or not rendered.endswith(")"):
        return False
    depth = 0
    for index, character in enumerate(rendered[len(prefix) - 1 :]):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index == len(rendered) - len(prefix)
    return False


class MetalNarrowVectorMixin:
    """Narrow integer vector conversions of ``MetalCodeGen``."""

    def metal_narrow_shape(self, value_type):
        """``(native scalar, lanes)`` of an 8- or 16-bit integer scalar or vector type."""
        if value_type is None:
            return None
        native = self.metal_narrow_integer_type(value_type)
        if native is None:
            return None
        if native[-1:] in {"2", "3", "4"}:
            return native[:-1], int(native[-1])
        return native, 1

    def metal_wide_integer_argument(self, expr):
        """``expr``, converted to ``int`` or ``uint`` components when it has fewer bits."""
        shape = self.metal_narrow_shape(self.expression_result_type(expr))
        if shape is None:
            return expr
        component, lanes = shape
        unsigned = component.startswith("u")
        name = (
            ("uint" if unsigned else "int")
            if lanes == 1
            else f"{'u' if unsigned else 'i'}vec{lanes}"
        )
        return FunctionCallNode(IdentifierNode(name), [expr])

    def metal_expression_has_narrow_type(self, expr, expected_type):
        """Whether ``expr`` has the 8- or 16-bit type ``expected_type`` in Metal already, so that no conversion is due."""
        shape = self.metal_narrow_shape(expected_type)
        if shape is None:
            return False
        actual = self.type_name_string(self.expression_result_type(expr)) or ""
        if self.metal_narrow_shape(actual) != shape:
            # Also a packed vector, which MSL converts in an initializer but not everywhere.
            return False
        if isinstance(expr, BinaryOpNode):
            # Only operations of vectors keep their component type.
            return shape[1] > 1
        if isinstance(expr, FunctionCallNode):
            name = self.function_call_name(expr)
            return (
                name in self.user_function_names
                or name == "buffer_load"
                or self.metal_explicit_as_type_target(name, expr.args) is not None
                or self.metal_bitcast_result_type(name, expr.args) is not None
            )
        return isinstance(expr, (IdentifierNode, MemberAccessNode, ArrayAccessNode))

    def metal_updates_narrow_value_in_place(self, value_type, operator, value):
        """Whether Metal's own ``x += value`` or ``x++`` gives the value of the source's update.

        A scalar is computed in ``int`` and converted back, as in C. MSL combines a vector with a vector of its own
        type, or with a scalar that it converts to the component type.
        """
        native, lanes = self.metal_narrow_shape(value_type)
        if lanes == 1 or integer_literal_fits(value, native):
            return True
        shape = self.metal_narrow_shape(self.expression_result_type(value))
        return shape in {(native, lanes), (native, 1)} or (
            operator in self.METAL_EXACT_INTEGER_COMPOUND_OPERATORS
            and self.vector_component_type(self.expression_result_type(value))
            in {"int", "uint"} | NARROW_COMPONENTS
        )

    def metal_conditional_common_type(self, true_type, false_type):
        """Common Metal vector type of conditional arms with different component types, else ``None``."""
        if true_type is None or false_type is None:
            return None
        mapped = [self.map_type(true_type), self.map_type(false_type)]
        if not all(isinstance(value, str) for value in mapped):
            return None
        widths = [self.vector_value_width(value) for value in mapped]
        if None in widths:
            # A scalar arm is splat by Metal itself.
            return None
        if widths[0] != widths[1]:
            return None
        components = [self.vector_component_type(value) for value in mapped]
        if components[0] == components[1] or any(
            component not in ARITHMETIC_COMPONENT_RANKS for component in components
        ):
            return None
        return f"{common_component(components)}{widths[0]}"

    def metal_conditional_arms(self, expr, true_code, false_code):
        """Conditional arms Metal accepts: vectors of one component type."""
        true_type = self.expression_result_type(expr.true_expr)
        false_type = self.expression_result_type(expr.false_expr)
        common = self.metal_conditional_common_type(true_type, false_type)
        if common is None:
            return true_code, false_code
        if self.map_type(true_type) != common:
            true_code = f"{common}({true_code})"
        if self.map_type(false_type) != common:
            false_code = f"{common}({false_code})"
        return true_code, false_code

    def metal_conditional_result_type(self, true_type, false_type):
        """Result type of a conditional whose arms need a common vector type, else ``None``."""
        common = self.metal_conditional_common_type(true_type, false_type)
        if common is None:
            return None
        narrow = [self.metal_narrow_shape(value) for value in (true_type, false_type)]
        if narrow[0] is not None and narrow[0] == narrow[1]:
            return true_type
        return common
