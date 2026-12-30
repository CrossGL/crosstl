"""Import of HLSL's implicit conversions in calls to intrinsics.

DXC converts the arguments of a componentwise intrinsic to one type: ``lerp(1, x, 0.25)`` interpolates between
floats, ``pow(2, i)`` raises a float, and ``dot(v, 1)`` repeats the scalar for every component of ``v``. A CrossGL
built-in takes arguments of matching types, so the importer writes those conversions out.

The bit intrinsics are the other way round: ``firstbithigh`` returns ``uint`` in HLSL while CrossGL's ``findMSB``
returns ``int``, and both give all bits set when no bit is found. The importer converts the result, so that
arithmetic on it stays unsigned.
"""

from __future__ import annotations

import re

from crosstl.translator.arithmetic_conversions import (
    ArithmeticScalarKind,
    source_integer_shape,
)

from .DirectxAst import BinaryOpNode, FunctionCallNode, UnaryOpNode
from .hlsl_matrix_import import _SCALAR_TYPES, _operator_text

__all__ = ["HLSLIntrinsicArgumentMixin"]

# Intrinsics that HLSL declares for floating-point operands only.
_FLOAT_INTRINSICS = frozenset(
    {
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "cos",
        "cosh",
        "cross",
        "degrees",
        "distance",
        "exp",
        "exp2",
        "faceforward",
        "floor",
        "fmod",
        "frac",
        "isfinite",
        "isinf",
        "isnan",
        "length",
        "lerp",
        "log",
        "log10",
        "log2",
        "normalize",
        "pow",
        "radians",
        "rcp",
        "reflect",
        "refract",
        "round",
        "rsqrt",
        "saturate",
        "sin",
        "sinh",
        "smoothstep",
        "sqrt",
        "step",
        "tan",
        "tanh",
        "trunc",
    }
)
# Intrinsics that convert only their first argument here: the other one is written, or counts powers of two.
_FLOAT_FIRST_INTRINSICS = frozenset({"frexp", "ldexp", "modf"})
# Intrinsics that HLSL declares for every numeric type: integer operands stay integers.
_NUMERIC_INTRINSICS = frozenset({"clamp", "dot", "max", "min"})
# The arguments that CrossGL wants as wide as the widest one. Its built-ins take a scalar in the other positions.
_WIDENED_ARGUMENTS = {
    "atan2": (0, 1),
    "clamp": (0,),
    "cross": (0, 1),
    "distance": (0, 1),
    "dot": (0, 1),
    "faceforward": (0, 1, 2),
    "fmod": (0, 1),
    "lerp": (0, 1),
    "max": (0,),
    "min": (0,),
    "pow": (0, 1),
    "reflect": (0, 1),
    "refract": (0, 1),
    "smoothstep": (2,),
    "step": (1,),
}
# Bit intrinsics whose result is unsigned for every operand type.
_UNSIGNED_RESULT_INTRINSICS = frozenset({"countbits", "firstbithigh", "firstbitlow"})
_REINTERPRETED_ELEMENTS = {"asfloat": "float", "asint": "int", "asuint": "uint"}
_INTEGER_LITERAL = re.compile(r"-?\d+")
_NATIVE_16 = frozenset({"float16_t", "int16_t", "uint16_t"})


def _literal_operand(arg):
    """Unsuffixed literals have plain Python types. FloatLiteral and IntegerLiteral carry explicit suffixes."""
    if isinstance(arg, UnaryOpNode) and _operator_text(arg.op) in {"+", "-"}:
        arg = arg.operand
    return type(arg) in {int, float}


def _native_intrinsic_element(name, args, elements):
    """DXC specializes a literal to the other operand's type before the intrinsic computes."""
    typed = {
        element for arg, element in zip(args, elements) if not _literal_operand(arg)
    }
    if typed == {"float16_t", "float"}:
        return "float"
    if typed == {"float16_t"}:
        return "float16_t"
    if (
        name != "lerp"
        and len(typed) == 1
        and typed <= {"int16_t", "uint16_t"}
        and "float" not in elements
    ):
        return next(iter(typed))
    return None


class HLSLIntrinsicArgumentMixin:
    """Members of ``HLSLToCrossGLConverter`` that give intrinsic calls HLSL's operand and result types."""

    def intrinsic_result_raw_type(self, expr):
        """The HLSL type of a call whose result type the intrinsic's name decides, otherwise ``None``."""
        name = self.normalize_hlsl_intrinsic_name(expr.name)
        if name in self.source_function_names or len(expr.args) != 1:
            return None
        if name in _UNSIGNED_RESULT_INTRINSICS:
            element = "uint"
        else:
            element = _REINTERPRETED_ELEMENTS.get(name)
        if element is None or self.matrix_expression_shape(expr.args[0]) is not None:
            return None
        width = self.hlsl_component_width(expr.args[0])
        if width is None:
            return None
        return element if width == 1 else f"{element}{width}"

    def unsigned_intrinsic_result(self, expr, name, call):
        """``call`` converted to the unsigned type that HLSL's bit intrinsic ``name`` returns."""
        if name not in _UNSIGNED_RESULT_INTRINSICS:
            return call
        raw_type = self.intrinsic_result_raw_type(expr)
        return call if raw_type is None else f"{self.map_type(raw_type)}({call})"

    def convert_intrinsic_arguments(self, name, args, rendered):
        """``rendered`` with the element type and width that HLSL's ``name`` converts ``args`` to."""
        if name in _FLOAT_FIRST_INTRINSICS and args:
            return [self.float_operand(args[0], rendered[0]), *rendered[1:]]
        if name not in _FLOAT_INTRINSICS and name not in _NUMERIC_INTRINSICS:
            return rendered
        if any(self.matrix_expression_shape(arg) is not None for arg in args):
            return rendered
        families = [self.hlsl_scalar_family(arg) for arg in args]
        widths = [self.hlsl_component_width(arg) for arg in args]
        if None in families or None in widths:
            return rendered
        elements = [self._element_raw_type(arg) for arg in args]
        element = self._intrinsic_element_type(name, args, families, elements)
        if element is None:
            return rendered
        vectors = [width for width in widths if width > 1]
        # Longer vectors were cut to the shortest one before.
        width = min(vectors, default=1)
        widened = _WIDENED_ARGUMENTS.get(name, ())
        return [
            self._intrinsic_argument(
                text,
                self._converted_element(arg, family, element, elements[index]),
                element,
                own_width,
                width if index in widened else min(own_width, width),
            )
            for index, (arg, family, own_width, text) in enumerate(
                zip(args, families, widths, rendered)
            )
        ]

    def float_operand(self, arg, rendered):
        """``rendered`` converted to ``float`` when ``arg`` is a scalar or vector of integers or booleans."""
        family = self.hlsl_scalar_family(arg)
        if family in {None, "float"} or self.matrix_expression_shape(arg) is not None:
            return rendered
        if family == "literal" and _INTEGER_LITERAL.fullmatch(rendered):
            return f"{rendered}.0"
        width = self.hlsl_component_width(arg) or 1
        element = "float" if width == 1 else f"float{width}"
        return f"{self.map_type(element)}({rendered})"

    def convert_select_values(self, args, rendered):
        """The two values of ``select(condition, a, b)`` in their common type, as wide as the widest argument."""
        if any(self.matrix_expression_shape(arg) is not None for arg in args):
            return rendered
        families = [self.hlsl_scalar_family(arg) for arg in args[1:]]
        widths = [self.hlsl_component_width(arg) for arg in args]
        if None in families or None in widths:
            return rendered
        if families == ["bool", "bool"]:
            element = "bool"
        else:
            element = self._intrinsic_element_type("select", args[1:], families)
        if element is None:
            return rendered
        width = max(widths)
        condition = rendered[0]
        if self.hlsl_scalar_family(args[0]) in {"int", "float", "literal"}:
            chosen = "bool" if widths[0] == 1 else f"bool{widths[0]}"
            condition = f"{self.map_type(chosen)}({condition})"
        return [condition] + [
            self._intrinsic_argument(
                text,
                self._converted_element(arg, family, element)
                or (
                    family == "literal"
                    and element == "uint"
                    and self._element_raw_type(arg) != "uint"
                ),
                element,
                own_width,
                width,
            )
            for arg, family, own_width, text in zip(
                args[1:], families, widths[1:], rendered[1:]
            )
        ]

    def first_component_text(self, node, rendered):
        """The operand of the cast ``node``, cut to its first component when a vector is cast to a scalar."""
        value = node.expression
        if self.resolve_integer_alias(node.target_type) not in _SCALAR_TYPES:
            return rendered
        if self.matrix_expression_shape(value) is not None:
            return rendered
        width = self.hlsl_component_width(value)
        if width is None or width < 2:
            return rendered
        return self.swizzle_rendered_expression(rendered, "x")

    def integer_quotient_operands(self, node, left, right):
        """The operands of ``/`` and ``%`` with HLSL's integer ``sign`` converted from CrossGL's float one.

        ``sign(x) / 2`` is an integer division in HLSL and gives zero. Other operators give the same value either way.
        """
        if self.binary_operator_text(node.op) not in {"/", "%"}:
            return left, right
        signs = [self._counts_signs(node.left), self._counts_signs(node.right)]
        if True not in signs or None in signs:
            return left, right
        return tuple(
            f"{self._integer_type_name(operand)}({text})" if is_sign else text
            for operand, text, is_sign in zip(
                (node.left, node.right), (left, right), signs
            )
        )

    def _counts_signs(self, expr):
        """``True`` for an integer built from ``sign`` calls, ``False`` for another integer, ``None`` otherwise."""
        if isinstance(expr, UnaryOpNode):
            return self._counts_signs(expr.operand)
        if isinstance(expr, BinaryOpNode) and self.binary_operator_text(expr.op) in {
            "+",
            "-",
            "*",
            "/",
            "%",
        }:
            sides = [self._counts_signs(expr.left), self._counts_signs(expr.right)]
            return None if None in sides else any(sides)
        if (
            isinstance(expr, FunctionCallNode)
            and isinstance(expr.name, str)
            and self.normalize_hlsl_intrinsic_name(expr.name) == "sign"
            and "sign" not in self.source_function_names
        ):
            width = self.hlsl_component_width(expr)
            return True if width is not None else None
        return False if self.hlsl_scalar_family(expr) in {"int", "literal"} else None

    def _integer_type_name(self, expr):
        width = self.hlsl_component_width(expr) or 1
        return self.map_type("int" if width == 1 else f"int{width}")

    def _intrinsic_element_type(self, name, args, families, elements=None):
        """The HLSL element type that ``name`` computes in, or ``None`` to keep the arguments as written."""
        if elements is None:
            elements = [self._element_raw_type(arg) for arg in args]
        if name in {"min", "max", "clamp", "lerp"} and _NATIVE_16.intersection(
            elements
        ):
            native = _native_intrinsic_element(name, args, elements)
            if native is not None:
                return native
        if name in _FLOAT_INTRINSICS or "float" in families:
            known = {
                element
                for element, family in zip(elements, families)
                if family == "float" and element
            }
            if len(known) > 1:
                return None
            return known.pop() if known else "float"
        shapes = [
            source_integer_shape(element) if element else None
            for element, family in zip(elements, families)
            if family == "int" or element == "uint"
        ]
        if None in shapes:
            return None
        if not shapes:
            return "int"
        unsigned = any(
            shape[0] == ArithmeticScalarKind.UNSIGNED_INTEGER for shape in shapes
        )
        kind = (
            ArithmeticScalarKind.UNSIGNED_INTEGER
            if unsigned
            else ArithmeticScalarKind.SIGNED_INTEGER
        )
        bits = max(shape[1] for shape in shapes)
        if bits < 32:
            return "uint16_t" if unsigned else "int16_t"
        return self.integer_scalar_raw_type(kind, bits)

    def _element_raw_type(self, expr):
        try:
            raw_type = self.expression_value_raw_type(expr)
        except ValueError:
            return None
        if not raw_type:
            return None
        raw_type = self.resolve_integer_alias(raw_type)
        return self.vector_element_raw_type(raw_type) or raw_type

    def _converted_element(self, arg, family, element, source=None):
        """Whether the element type of ``arg`` changes: ``"literal"``, ``True`` or ``False``."""
        if element in _NATIVE_16 and _literal_operand(arg):
            return True
        if element == "float" and source == "float16_t":
            return True
        if family == "literal":
            return "literal" if self._type_family(element) == "float" else False
        if family != self._type_family(element):
            return True
        return family == "int" and (source or self._element_raw_type(arg)) != element

    def _intrinsic_argument(self, text, converted, element, own_width, width):
        if own_width < width:
            return f"{self.map_type(f'{element}{width}')}({text})"
        if not converted:
            return text
        if converted == "literal" and _INTEGER_LITERAL.fullmatch(text):
            return f"{text}.0"
        target = element if own_width == 1 else f"{element}{min(own_width, width)}"
        return f"{self.map_type(target)}({text})"
