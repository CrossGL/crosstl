"""glam's matrix and vector API, and num_traits' float functions, written as the CrossGL operations they compute.

spirv_std re-exports glam 0.30, whose types the importer maps to CrossGL's (``Mat4`` is ``mat4``). glam stores a
matrix as columns named ``x_axis`` to ``w_axis``, which CrossGL indexes, and spells as methods what CrossGL writes as
operators or built-in functions. Each lowering here computes what glam's source computes (``src/f32/mat4.rs``,
``src/f32/vec3.rs``, ``src/bool/bvec3.rs``):

- ``MatN::from_cols(c0, ..)`` is the column constructor; ``from_mat2/3/4`` and ``Mat3A`` conversions keep the
  upper-left corner and fill the rest from the identity, as CrossGL's matrix-from-matrix constructor does;
  ``from_cols_array(&a)`` reads the array in column order; ``from_diagonal(v)`` puts ``v`` on the diagonal.
- ``m.col(i)`` and ``m.x_axis`` are ``m[i]``; ``m.row(i)`` is ``transpose(m)[i]``; ``mul_vecN``, ``mul_matN``,
  ``add_matN``, ``sub_matN``, ``mul_scalar`` and ``div_scalar`` are the operators glam's ``Mul``/``Add``/``Sub``/
  ``Div`` impls forward to; ``mul_transpose_vecN(v)`` is ``transpose(m) * v``, which CrossGL writes ``v * m``.
- ``Mat4::transform_point3(p)`` is ``(m * vec4(p, 1.0)).xyz`` (the ``w_axis * 1.0`` term is exact), and
  ``transform_vector3(v)`` is ``mat3(m) * v``, which leaves ``w_axis`` out as glam does; ``Mat3::transform_point2``
  and ``transform_vector2`` likewise.
- ``cmpeq`` .. ``cmpge`` are CrossGL's component-wise relational functions; ``BVecN::all/any`` reduce a bool vector;
  ``as_vecN`` and the other ``as_`` conversions are CrossGL conversions, as Rust's ``as`` casts are.
- ``wrapping_add/sub/mul`` (and the ``_signed``/``_unsigned`` forms, which convert the other operand by its bits)
  are CrossGL's integer operators, whose results wrap modulo 2^32 (GLSL 4.60 section 5.9).
- num_traits' ``f32::nan()`` and its other constant functions are the constants; ``x.log(b)`` is
  ``ln(x) / ln(b)``, num_traits' definition; ``copysign`` and ``is_sign_negative``/``is_sign_positive`` read the
  sign bit, so they hold for zeros and NaNs too.

A lowering that names an operand more than once needs an operand without side effects; any other operand is
refused, through :meth:`RustExactMethodMixin._exact_operands_are_pure`.
"""

from __future__ import annotations

import re

from .RustAst import (
    ArrayAccessNode,
    ArrayNode,
    FunctionCallNode,
    MemberAccessNode,
    ReferenceNode,
    VariableNode,
)

_MATRIX = re.compile(r"^(d?)mat([234])(?:x([234]))?$")
_VECTOR = re.compile(r"^(b|i|u|d)?vec([234])$")
_FLOAT_VECTOR = re.compile(r"^d?vec[234]$")
_INTEGER_VECTOR = re.compile(r"^[iu]vec[234]$")
_FLOAT_SCALARS = frozenset({"float", "double"})
_INTEGER_SCALARS = frozenset({"int", "uint"})
_COMPONENTS = "xyzw"
_AXES = {"x_axis": 0, "y_axis": 1, "z_axis": 2, "w_axis": 3}

COMPARISONS = {
    "cmpeq": "equal",
    "cmpne": "notEqual",
    "cmplt": "lessThan",
    "cmple": "lessThanEqual",
    "cmpgt": "greaterThan",
    "cmpge": "greaterThanEqual",
}
_WRAPPING = {"wrapping_add": "+", "wrapping_sub": "-", "wrapping_mul": "*"}
# ``wrapping_add_unsigned`` on an IVec takes a UVec, ``wrapping_add_signed`` on a UVec an IVec.
_WRAPPING_MIXED = re.compile(r"^(wrapping_(?:add|sub))_(?:signed|unsigned)$")
_MATRIX_OPERATORS = re.compile(r"^(mul_vec|mul_mat|add_mat|sub_mat)([234]a?)$")
_MATRIX_SCALAR_OPERATORS = {"mul_scalar": "*", "div_scalar": "/"}
_MATRIX_FUNCTIONS = frozenset({"transpose", "determinant", "inverse"})
_MUL_TRANSPOSE = re.compile(r"^mul_transpose_vec[234]a?$")
_CONVERSION = re.compile(r"^as_(d|i|u)?(vec|mat)([234])(a?)$")
_FROM_MATRIX = re.compile(r"^from_mat([234])(a?)$")
# The ``a`` forms take and return the 16-byte aligned ``Vec3A``, which holds the same values.
_POINT_METHODS = frozenset(
    f"transform_{kind}3{form}" for kind in ("point", "vector") for form in ("", "a")
)
_SCALARS = {"": "float", "d": "double", "i": "int", "u": "uint", "b": "bool"}
_VECTOR_REDUCTIONS = frozenset(
    "distance distance_squared dot element_product element_sum length length_recip length_squared max_element "
    "min_element perp_dot".split()
)
_ELEMENTWISE = frozenset(
    "abs ceil clamp cos cross div_euclid exp exp2 floor fract fract_gl lerp ln log2 max min mul_add normalize "
    "normalize_or_zero powf recip reflect refract rem_euclid round signum sin sqrt step trunc".split()
)
_FLOAT_CONSTANTS = {
    "nan": "uintBitsToFloat(0x7fc00000u)",
    "infinity": "uintBitsToFloat(0x7f800000u)",
    "neg_infinity": "uintBitsToFloat(0xff800000u)",
    "neg_zero": "uintBitsToFloat(0x80000000u)",
    "epsilon": "1.1920929e-7",
    "max_value": "3.4028234663852886e+38",
    "min_value": "-3.4028234663852886e+38",
    "min_positive_value": "1.17549435e-38",
}
_FLOAT_TYPE_PATHS = frozenset({"f32", "spirv_std::num_traits::Float", "Float"})
_SIGN_BIT = "0x80000000u"
_MAGNITUDE_BITS = "0x7fffffffu"

GLAM_METHOD_NAMES = frozenset(
    set(COMPARISONS)
    | set(_WRAPPING)
    | set(_MATRIX_SCALAR_OPERATORS)
    | _MATRIX_FUNCTIONS
    | {
        "wrapping_neg",
        "col",
        "row",
        "test",
        "bitmask",
        "element_sum",
        "element_product",
        "saturate",
        "midpoint",
        "copysign",
        "is_sign_negative",
        "is_sign_positive",
        "log",
        "acosh",
        "asinh",
        "atanh",
        "diagonal",
        "transform_point2",
        "transform_vector2",
    }
    | _POINT_METHODS
)


def is_glam_method_name(name: str) -> bool:
    """Whether ``name`` is a method :meth:`RustGlamApiMixin.format_glam_method_call` may lower."""
    return (
        name in GLAM_METHOD_NAMES
        or _WRAPPING_MIXED.match(name) is not None
        or _MATRIX_OPERATORS.match(name) is not None
        or _MUL_TRANSPOSE.match(name) is not None
        or _CONVERSION.match(name) is not None
    )


def _matrix_shape(mapped):
    """``(prefix, columns, rows)`` of a CrossGL matrix type name, or ``None``."""
    match = _MATRIX.match(mapped or "")
    if match is None:
        return None
    columns = int(match.group(2))
    rows = int(match.group(3) or columns)
    return match.group(1), columns, rows


def _vector_shape(mapped):
    """``(prefix, size)`` of a CrossGL vector type name, ``prefix`` ``""`` for float, or ``None``."""
    match = _VECTOR.match(mapped or "")
    if match is None:
        return None
    return match.group(1) or "", int(match.group(2))


class RustGlamApiMixin:
    """Members of ``RustToCrossGLConverter`` for glam's matrix and vector API (module docstring)."""

    def glam_mapped_type(self, value_type):
        """The CrossGL type name of an inferred Rust value type, or ``""``."""
        if not isinstance(value_type, str) or not value_type:
            return ""
        mapped = self.map_type(self.normalize_receiver_type(value_type))
        return mapped.strip() if isinstance(mapped, str) else ""

    def glam_operand_type(self, node):
        return self.glam_mapped_type(self.infer_value_type(node))

    # Matrix columns ---------------------------------------------------------------------------------------------

    def format_glam_matrix_axis(self, receiver_node, obj, member):
        """``m[i]`` for glam's ``m.x_axis`` .. ``m.w_axis`` on a matrix, else ``None``."""
        index = _AXES.get(member)
        if index is None:
            return None
        shape = _matrix_shape(self.glam_operand_type(receiver_node))
        if shape is None or index >= shape[1]:
            return None
        return f"{obj}[{index}]"

    def infer_glam_value_type(self, expression):
        """The CrossGL type of a glam column read or of a call this module lowers, else ``None``."""
        if isinstance(expression, MemberAccessNode) and expression.member in _AXES:
            shape = _matrix_shape(self.glam_operand_type(expression.object))
            if shape is not None:
                return f"{shape[0]}vec{shape[2]}"
        if isinstance(expression, MemberAccessNode):
            component = self._infer_glam_component_type(expression)
            if component is not None:
                return component
        if isinstance(expression, ArrayAccessNode) and isinstance(
            expression.array, FunctionCallNode
        ):
            return self.infer_glam_array_element_type(expression)
        return None

    def _infer_glam_component_type(self, expression):
        """The scalar type of ``v.x`` for a vector or quaternion ``v``, or ``None``."""
        if expression.member not in _COMPONENTS:
            return None
        receiver = self.infer_value_type(expression.object)
        vector = _vector_shape(
            self.map_quaternion_type(receiver) or self.glam_mapped_type(receiver)
        )
        return None if vector is None else _SCALARS[vector[0]]

    def swizzled_type(self, receiver_type, method_name):
        """The CrossGL type of the components ``v.zyx()`` of a vector, or ``None``."""
        vector = _vector_shape(self.glam_mapped_type(receiver_type))
        if vector is None:
            return None
        width = len(method_name)
        return _SCALARS[vector[0]] if width == 1 else f"{vector[0]}vec{width}"

    def infer_glam_method_return_type(self, method_name, receiver_type, args):
        """The CrossGL result type of glam method ``method_name`` on ``receiver_type``, else ``None``."""
        if not isinstance(method_name, str):
            return None
        mapped = self.glam_mapped_type(receiver_type)
        matrix = _matrix_shape(mapped)
        vector = _vector_shape(mapped)
        conversion = _CONVERSION.match(method_name)
        if conversion is not None and not args:
            prefix, kind, size, _aligned = conversion.groups()
            if kind == "mat":
                return f"{prefix or ''}mat{size}" if matrix else None
            return f"{prefix or ''}vec{size}" if vector else None
        if matrix is not None:
            prefix, columns, rows = matrix
            if method_name in {"col"} and len(args) == 1:
                return f"{prefix}vec{rows}"
            if method_name == "row" and len(args) == 1:
                return f"{prefix}vec{columns}"
            if method_name == "determinant" and not args:
                return "double" if prefix else "float"
            if method_name in {"transpose", "inverse"} and not args:
                return f"{prefix}mat{rows}x{columns}" if rows != columns else mapped
            if method_name == "diagonal" and not args:
                return f"{prefix}vec{columns}"
            if method_name in _POINT_METHODS:
                return f"{prefix}vec3"
            if method_name in {"transform_point2", "transform_vector2"}:
                return f"{prefix}vec2"
            operator = _MATRIX_OPERATORS.match(method_name)
            if operator is not None:
                return (
                    f"{prefix}vec{rows}" if operator.group(1) == "mul_vec" else mapped
                )
            if method_name in _MATRIX_SCALAR_OPERATORS:
                return mapped
            if _MUL_TRANSPOSE.match(method_name):
                return f"{prefix}vec{columns}"
            return None
        if vector is not None:
            prefix, size = vector
            if method_name in COMPARISONS and len(args) == 1:
                return f"bvec{size}"
            if prefix == "b" and method_name in {"all", "any", "test"}:
                return "bool"
            if prefix == "b" and method_name == "bitmask":
                return "uint"
            if method_name in _VECTOR_REDUCTIONS and prefix != "b":
                return _SCALARS[prefix]
            if method_name in _ELEMENTWISE and prefix != "b":
                return mapped
            if self._is_wrapping_method(method_name):
                return mapped
            if method_name in {"saturate", "midpoint", "copysign"}:
                return mapped
        if mapped in _INTEGER_SCALARS and self._is_wrapping_method(method_name):
            return mapped
        return None

    @staticmethod
    def _is_wrapping_method(method_name):
        return (
            method_name == "wrapping_neg"
            or method_name in _WRAPPING
            or _WRAPPING_MIXED.match(method_name) is not None
        )

    # Methods ----------------------------------------------------------------------------------------------------

    def format_glam_method_call(
        self, method_name, obj, args, arg_nodes, receiver_type, receiver_node
    ):
        """The CrossGL of glam's ``obj.method_name(args)`` (module docstring), or ``None``."""
        mapped = self.glam_mapped_type(receiver_type)
        matrix = _matrix_shape(mapped)
        if matrix is not None:
            return self._format_glam_matrix_method(
                method_name, obj, args, arg_nodes, matrix, receiver_node
            )
        vector = _vector_shape(mapped)
        if vector is not None:
            return self._format_glam_vector_method(
                method_name, obj, args, arg_nodes, vector, receiver_node
            )
        if mapped in _FLOAT_SCALARS:
            return self._format_float_method(
                method_name, obj, args, arg_nodes, mapped, receiver_node
            )
        if mapped in _INTEGER_SCALARS:
            return self._format_wrapping(method_name, obj, args, arg_nodes, mapped)
        return None

    def _format_glam_matrix_method(
        self, method_name, obj, args, arg_nodes, shape, receiver_node
    ):
        prefix, columns, rows = shape
        if method_name == "col" and len(args) == 1:
            return f"{obj}[{args[0]}]"
        if method_name == "row" and len(args) == 1:
            return f"transpose({obj})[{args[0]}]"
        if method_name in _MATRIX_FUNCTIONS and not args:
            if method_name != "transpose" and rows != columns:
                return None
            return f"{method_name}({obj})"
        operator = _MATRIX_OPERATORS.match(method_name)
        if operator is not None and len(args) == 1:
            symbol = {"mul_vec": "*", "mul_mat": "*", "add_mat": "+", "sub_mat": "-"}
            return f"({obj} {symbol[operator.group(1)]} {args[0]})"
        if method_name in _MATRIX_SCALAR_OPERATORS and len(args) == 1:
            return f"({obj} {_MATRIX_SCALAR_OPERATORS[method_name]} {args[0]})"
        if _MUL_TRANSPOSE.match(method_name) and len(args) == 1:
            return f"({args[0]} * {obj})"
        conversion = _CONVERSION.match(method_name)
        if conversion is not None and not args and conversion.group(2) == "mat":
            target = f"{conversion.group(1) or ''}mat{conversion.group(3)}"
            return f"{target}({obj})"
        if method_name == "diagonal" and not args and rows == columns:
            if not self._exact_operands_are_pure(obj, receiver_node, arg_nodes):
                return self._refuse_exact_method(method_name)
            lanes = ", ".join(f"{obj}[{i}][{i}]" for i in range(columns))
            return f"{prefix}vec{columns}({lanes})"
        if len(args) == 1 and columns == rows == 4:
            method_name = method_name.removesuffix("a")
            if method_name == "transform_point3":
                return f"({obj} * {prefix}vec4({args[0]}, 1.0)).xyz"
            if method_name == "transform_vector3":
                return f"({prefix}mat3({obj}) * {args[0]})"
        if len(args) == 1 and columns == rows == 3:
            if method_name == "transform_point2":
                return f"({obj} * {prefix}vec3({args[0]}, 1.0)).xy"
            if method_name == "transform_vector2":
                return f"({prefix}mat2({obj}) * {args[0]})"
        return None

    def _format_glam_vector_method(
        self, method_name, obj, args, arg_nodes, shape, receiver_node
    ):
        prefix, size = shape
        if method_name in COMPARISONS and len(args) == 1 and prefix != "b":
            return f"{COMPARISONS[method_name]}({obj}, {args[0]})"
        if prefix == "b":
            if method_name in {"all", "any"} and not args:
                return f"{method_name}({obj})"
            if method_name == "test" and len(args) == 1:
                return f"{obj}[{args[0]}]"
            if method_name == "bitmask" and not args:
                if not self._exact_operands_are_pure(obj, receiver_node, arg_nodes):
                    return self._refuse_exact_method(method_name)
                bits = " | ".join(
                    f"(uint({obj}.{c}) << {i}u)"
                    for i, c in enumerate(_COMPONENTS[:size])
                )
                return f"({bits})"
            return None
        conversion = _CONVERSION.match(method_name)
        if conversion is not None and not args and conversion.group(2) == "vec":
            target_size = int(conversion.group(3))
            if target_size != size:
                return None
            return f"{conversion.group(1) or ''}vec{target_size}({obj})"
        if method_name in {"element_sum", "element_product"} and not args:
            if not self._exact_operands_are_pure(obj, receiver_node, arg_nodes):
                return self._refuse_exact_method(method_name)
            symbol = " + " if method_name == "element_sum" else " * "
            return "(" + symbol.join(f"{obj}.{c}" for c in _COMPONENTS[:size]) + ")"
        mapped = f"{prefix}vec{size}"
        if prefix in {"", "d"}:
            if method_name == "saturate" and not args:
                return f"clamp({obj}, {mapped}(0.0), {mapped}(1.0))"
            if method_name == "midpoint" and len(args) == 1:
                return f"(({obj} + {args[0]}) * 0.5)"
            if method_name == "copysign" and len(args) == 1 and prefix == "":
                return _copysign(obj, args[0])
            return None
        return self._format_wrapping(method_name, obj, args, arg_nodes, mapped)

    def _format_wrapping(self, method_name, obj, args, arg_nodes, mapped):
        """``wrapping_add/sub/mul/neg`` of an integer scalar or vector as CrossGL's wrapping integer operators."""
        if method_name == "wrapping_neg" and not args:
            zero = "0u" if mapped.startswith("u") else "0"
            return f"({zero if mapped in ('int', 'uint') else f'{mapped}({zero})'} - {obj})"
        if len(args) != 1:
            return None
        if method_name in _WRAPPING:
            return f"({obj} {_WRAPPING[method_name]} {args[0]})"
        mixed = _WRAPPING_MIXED.match(method_name)
        if mixed is not None:
            symbol = _WRAPPING[mixed.group(1)]
            return f"({obj} {symbol} {mapped}({args[0]}))"
        return None

    def _format_float_method(
        self, method_name, obj, args, arg_nodes, mapped, receiver_node
    ):
        if mapped != "float":
            return None
        if method_name in {"acosh", "asinh", "atanh"} and not args:
            return f"{method_name}({obj})"
        if method_name == "log" and len(args) == 1:
            return f"(log({obj}) / log({args[0]}))"
        if method_name == "copysign" and len(args) == 1:
            return _copysign(obj, args[0])
        if method_name in {"is_sign_negative", "is_sign_positive"} and not args:
            relation = "!=" if method_name == "is_sign_negative" else "=="
            return f"((floatBitsToUint({obj}) & {_SIGN_BIT}) {relation} 0u)"
        return None

    # Associated functions ---------------------------------------------------------------------------------------

    def format_glam_associated_call(self, mapped_type, function, args, arg_nodes):
        """The CrossGL of glam's ``Type::function(args)`` for the CrossGL type ``mapped_type``, or ``None``."""
        shape = _matrix_shape(mapped_type)
        if shape is None:
            return None
        prefix, columns, rows = shape
        if function == "from_cols" and len(args) == columns:
            return f"{mapped_type}({', '.join(args)})"
        source = _FROM_MATRIX.match(function)
        if source is not None and len(args) == 1 and columns == rows:
            return f"{mapped_type}({args[0]})"
        if function == "from_cols_array" and len(args) == 1:
            matrix = self._format_from_cols_array(
                mapped_type, columns * rows, arg_nodes
            )
            return matrix or self.refuse_import(
                f"'{function}' with an operand that is not a named array or an array literal of "
                f"{columns * rows} floats",
                placeholder="0",
            )
        if function == "from_diagonal" and len(args) == 1 and columns == rows:
            if not self._exact_operands_are_pure(args[0], arg_nodes[0], []):
                return self._refuse_exact_method(function)
            zero = "0.0"
            lanes = [
                f"{args[0]}.{_COMPONENTS[c]}" if c == r else zero
                for c in range(columns)
                for r in range(rows)
            ]
            return f"{mapped_type}({', '.join(lanes)})"
        return None

    def infer_glam_associated_return_type(self, mapped_type, function, args):
        shape = _matrix_shape(mapped_type)
        if shape is None:
            return None
        if (
            function in {"from_cols", "from_cols_array", "from_diagonal"}
            or _FROM_MATRIX.match(function) is not None
        ):
            return mapped_type
        return None

    def _format_from_cols_array(self, mapped_type, count, arg_nodes):
        """``matN(a[0], ..)`` for ``MatN::from_cols_array(&a)``, ``a`` a named array or an array literal of ``count`` floats."""
        node = arg_nodes[0] if arg_nodes else None
        if isinstance(node, ReferenceNode):
            node = node.expression
        if isinstance(node, ArrayNode):
            if node.size is not None or len(node.elements) != count:
                return None
            elements = [self.generate_expression(element) for element in node.elements]
            return f"{mapped_type}({', '.join(elements)})"
        if not isinstance(node, (VariableNode, str)):
            return None
        name = self.generate_expression(node)
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
            return None
        array_type = self.lookup_value_type(name)
        if not isinstance(array_type, str) or not array_type.replace(" ", "").endswith(
            f";{count}]"
        ):
            mapped = self.glam_mapped_type(array_type)
            if not mapped.endswith(f"[{count}]"):
                return None
        elements = ", ".join(f"{name}[{i}]" for i in range(count))
        return f"{mapped_type}({elements})"

    def format_float_trait_constant_call(self, function_name, args):
        """num_traits' ``f32::nan()`` and the other constant functions as CrossGL constants, else ``None``."""
        if args or not isinstance(function_name, str) or "::" not in function_name:
            return None
        type_path, name = function_name.rsplit("::", 1)
        if type_path not in _FLOAT_TYPE_PATHS or name not in _FLOAT_CONSTANTS:
            return None
        if self.is_user_defined_function(function_name):
            return None
        return _FLOAT_CONSTANTS[name]


def _copysign(magnitude, sign):
    """``magnitude`` with the sign bit of ``sign``, for float scalars and vectors alike."""
    return (
        f"uintBitsToFloat((floatBitsToUint({magnitude}) & {_MAGNITUDE_BITS}) | "
        f"(floatBitsToUint({sign}) & {_SIGN_BIT}))"
    )
