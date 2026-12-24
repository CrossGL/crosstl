"""Matrix operators and built-in functions in Mojo output.

A matrix is a structure of columns (:meth:`.mojo_vector_ops.MojoVectorOpMixin.generate_matrix_type`). GLSL's operators on
matrices (GLSL 4.60 section 5.9) and its matrix functions (section 8.6) become methods of that structure or functions
beside it:

* ``m * v``, and ``m * m`` of square matrices, are ``__mul__``; a product with another shape is a function, since its
  result is a third structure;
* ``v * m`` is ``transform_row``, the dot product of ``v`` and each column;
* ``+``, ``-`` and ``/`` work per component, and so does ``*`` with a scalar, which is a matrix filled with it;
* ``==`` compares every component;
* ``transpose``, ``determinant``, ``inverse``, ``outerProduct`` and ``matrixCompMult`` are written out, since Mojo has
  no matrix functions.

Only what the program uses is written. A three-component column takes four lanes; no operation reads the fourth.
"""

from ..refusals import MojoRefusal
from .mojo_tables import MOJO_DTYPE_INFO, MOJO_MATRIX_TYPES, MOJO_SCALAR_DTYPES

_FLOAT_DTYPES = frozenset({"DType.float16", "DType.float32", "DType.float64"})
_PER_COMPONENT = {"+": "__add__", "-": "__sub__", "/": "__truediv__"}
_EQUALITY = frozenset({"==", "!="})
MOJO_MATRIX_FUNCTIONS = {
    "transpose": 1,
    "determinant": 1,
    "inverse": 1,
    "outerProduct": 2,
    "matrixCompMult": 2,
}


def _canonical_names():
    names = {}
    for name, key in MOJO_MATRIX_TYPES.items():
        names.setdefault(key, name)
    return names


_NAMES = _canonical_names()


def _minor(columns, rows):
    """The determinant of the submatrix of ``m`` with these columns and rows."""
    if len(columns) == 1:
        return f"m.c{columns[0]}[{rows[0]}]"
    terms = []
    for index, column in enumerate(columns):
        rest = _minor(columns[:index] + columns[index + 1 :], rows[1:])
        product = f"m.c{column}[{rows[0]}] * {rest}"
        terms.append(f"- {product}" if index % 2 else f"+ {product}")
    return "(" + " ".join(terms)[2:] + ")"


class MojoMatrixOpMixin:
    """Lowers matrix operators and matrix built-in functions."""

    def require_matrix_method(self, info, method):
        self.required_matrix_types.add(info)
        self.required_matrix_methods.setdefault(info, set()).add(method)

    def matrix_operands(self, left_type, right_type):
        """``(kind, info)`` of both operands when one is a matrix: ``matrix``, ``vector`` or ``scalar``."""

        def operand(type_name):
            name = self.type_name(type_name) if type_name is not None else None
            matrix = self.matrix_type_info(name)
            if matrix is not None:
                return "matrix", matrix
            vector = self.vector_type_info(name)
            if vector is not None:
                return "vector", vector
            return "scalar", MOJO_SCALAR_DTYPES.get(name)

        left, right = operand(left_type), operand(right_type)
        return (left, right) if "matrix" in (left[0], right[0]) else None

    def matrix_binary_result_type(self, op, left_type, right_type):
        """The type of ``left op right`` when an operand is a matrix, else ``None``."""
        operands = self.matrix_operands(left_type, right_type)
        if operands is None:
            return None
        (left_kind, left), (right_kind, right) = operands
        op = self.map_operator(op)
        if op in _EQUALITY:
            return "bool"
        if op != "*" or "scalar" in (left_kind, right_kind):
            return left_type if left_kind == "matrix" else right_type
        if left_kind == "vector":
            return self.vector_type_name_for_dtype_width(right[0], right[1])
        if right_kind == "vector":
            return self.vector_type_name_for_dtype_width(left[0], left[2])
        return _NAMES.get((left[0], right[1], left[2]))

    def generate_matrix_binary_op(self, expr):
        """``left op right`` when an operand is a matrix, else ``None``."""
        left_type = self.expression_result_type(expr.left)
        right_type = self.expression_result_type(expr.right)
        if self.matrix_operands(left_type, right_type) is None:
            return None
        return self.matrix_operation(
            self.map_operator(expr.op),
            left_type,
            self.generate_expression(expr.left),
            right_type,
            self.generate_expression(expr.right),
        )

    def matrix_operation(self, op, left_type, left, right_type, right):
        """The Mojo text of ``left op right`` for two rendered operands of which one is a matrix."""
        (left_kind, left_info), (right_kind, right_info) = self.matrix_operands(
            left_type, right_type
        )
        matrix = left_info if left_kind == "matrix" else right_info
        dtype = matrix[0]
        if op not in _PER_COMPONENT and op not in _EQUALITY and op != "*":
            raise MojoRefusal(f"operator {op} on a matrix has no Mojo lowering")
        if op == "/" and dtype not in _FLOAT_DTYPES:
            raise MojoRefusal("division of an integer matrix has no Mojo lowering")
        if op == "*" and "scalar" not in (left_kind, right_kind):
            return self._matrix_product(
                left_kind, left_info, left, right_kind, right_info, right
            )
        if left_kind == "vector" or right_kind == "vector":
            raise MojoRefusal(
                f"operator {op} on a matrix and a vector has no Mojo lowering"
            )
        if left_kind == "scalar":
            left = self._filled_matrix(matrix, left_info, left)
        elif right_kind == "scalar":
            right = self._filled_matrix(matrix, right_info, right)
        elif left_info != right_info:
            raise MojoRefusal(f"operator {op} on matrices of different types")
        if op == "*":
            self.require_matrix_method(matrix, "component_product")
            return f"({left}).component_product({right})"
        if op in _EQUALITY:
            self.require_matrix_method(matrix, "__eq__")
            return (
                f"({left} == {right})" if op == "==" else f"(not ({left} == {right}))"
            )
        self.require_matrix_method(matrix, _PER_COMPONENT[op])
        return f"({left} {op} {right})"

    def _matrix_product(
        self, left_kind, left_info, left, right_kind, right_info, right
    ):
        if left_info[0] != right_info[0]:
            raise MojoRefusal("a product of a matrix and another component type")
        if left_kind == "vector":
            _dtype, columns, rows = right_info
            if left_info[1] != rows:
                raise MojoRefusal("a vector-matrix product of different sizes")
            self.require_matrix_method(right_info, "transform_row")
            return f"({right}).transform_row({left})"
        dtype, columns, rows = left_info
        if columns != (right_info[1] if right_kind == "vector" else right_info[2]):
            raise MojoRefusal("a matrix product of different sizes")
        self.required_matrix_types.add(left_info)
        if right_kind == "vector":
            if columns != rows:
                self.require_matrix_method(left_info, "transform")
            return f"({left} * {right})"
        if left_info == right_info and columns == rows:
            return f"({left} * {right})"
        product = (dtype, right_info[1], rows)
        self.require_matrix_method(left_info, "transform")
        self.required_matrix_types.update((right_info, product))
        self.required_matrix_functions.add(("product", left_info, right_info))
        return f"_crossgl_matrix_product({left}, {right})"

    def _filled_matrix(self, matrix, scalar_dtype, scalar):
        dtype = matrix[0]
        if scalar_dtype is None:
            raise MojoRefusal("a matrix operand of unknown type")
        if scalar_dtype == "DType.bool":
            scalar = self.bool_cast_text(scalar, dtype) or scalar
        elif scalar_dtype != dtype:
            scalar = f"{self.map_type(MOJO_DTYPE_INFO[dtype][0])}({scalar})"
        self.require_matrix_method(matrix, "filled")
        return f"{self.matrix_type_name(*matrix)}.filled({scalar})"

    def generate_matrix_compound_assignment(self, node, indent):
        """``target op= value`` with a matrix operand, written as an assignment; ``None`` without one.

        A target's or value's own side effects go to the statements before it, once.
        """
        operator = self.map_operator(node.operator)
        left_type = self.expression_result_type(node.left)
        right_type = self.expression_result_type(node.right)
        if (
            operator == "="
            or self.matrix_operands(left_type, right_type) is None
            or self.type_name(
                self.matrix_binary_result_type(operator[:-1], left_type, right_type)
            )
            != self.type_name(left_type)
        ):
            return None
        self.validate_resource_write_access(node.left, "assignment")
        left_prelude, left = self.generate_expression_with_prelude(node.left, indent)
        prelude, right = self.generate_expression_with_prelude(node.right, indent)
        value = self.matrix_operation(operator[:-1], left_type, left, right_type, right)
        return f"{left_prelude}{prelude}{'    ' * indent}{left} = {value}\n"

    def increment_assignment(self, node, target):
        """The Mojo statement that adds one to ``target`` or subtracts one from it."""
        operator = self.increment_assignment_operator(node)
        info = self.matrix_type_info(self.expression_result_type(node.operand))
        if info is None:
            return f"{target} {operator} 1"
        self.require_matrix_method(info, _PER_COMPONENT[operator[0]])
        one = self._filled_matrix(info, info[0], "1")
        return f"{target} = {target} {operator[0]} {one}"

    def generate_matrix_negation(self, expr, operand):
        """``-m`` for a matrix operand, else ``None``."""
        info = self.matrix_type_info(self.expression_result_type(expr.operand))
        if info is None:
            return None
        self.require_matrix_method(info, "__neg__")
        return f"(-{operand})"

    def matrix_function_operands(self, name, args):
        """The matrix or vector info of each argument of the matrix built-in ``name``, else ``None``."""
        if MOJO_MATRIX_FUNCTIONS.get(name) != len(
            args
        ) or self.is_user_defined_function(name):
            return None
        types = [self.expression_result_type(arg) for arg in args]
        lookup = (
            self.vector_type_info if name == "outerProduct" else self.matrix_type_info
        )
        infos = [lookup(type_name) for type_name in types]
        return None if None in infos else infos

    def matrix_function_result_type(self, name, args):
        infos = self.matrix_function_operands(name, args)
        if infos is None:
            return None
        if name == "determinant":
            return MOJO_DTYPE_INFO[infos[0][0]][0]
        if name == "outerProduct":
            (dtype, rows, *_), (_dtype, columns, *_) = infos
            return _NAMES.get((dtype, columns, rows))
        dtype, columns, rows = infos[0]
        if name == "transpose":
            return _NAMES.get((dtype, rows, columns))
        return _NAMES.get((dtype, columns, rows))

    def generate_matrix_function_call(self, name, args):
        """A call of a matrix built-in, else ``None``."""
        infos = self.matrix_function_operands(name, args)
        if infos is None:
            return None
        values = [self.generate_expression(arg) for arg in args]
        first = infos[0]
        if name == "outerProduct":
            second = infos[1]
            if first[0] != second[0]:
                raise MojoRefusal("outerProduct of different component types")
            matrix = (first[0], second[1], first[1])
            self.required_matrix_types.add(matrix)
            self.required_matrix_functions.add(("outer_product", matrix, matrix))
            return f"_crossgl_matrix_outer_product_c{second[1]}_r{first[1]}({', '.join(values)})"
        self.required_matrix_types.add(first)
        if name == "matrixCompMult":
            if infos[1] != first:
                raise MojoRefusal("matrixCompMult of different matrix types")
            self.require_matrix_method(first, "component_product")
            return f"({values[0]}).component_product({values[1]})"
        dtype, columns, rows = first
        if name == "transpose":
            self.required_matrix_types.add((dtype, rows, columns))
        elif columns != rows or dtype not in _FLOAT_DTYPES:
            raise MojoRefusal(f"{name} needs a square matrix of floating-point values")
        self.required_matrix_functions.add((name, first, first))
        return f"_crossgl_matrix_{name}({values[0]})"

    def matrix_resize(self, source, target, argument):
        """The constructor of the matrix ``target`` from a smaller matrix or one of another component type.

        A component without a counterpart in ``source`` is the identity matrix's (GLSL 4.60 section 5.4.2).
        """
        self.required_matrix_types.update((source, target))
        self.required_matrix_functions.add(("resize", source, target))
        name = self.matrix_type_name(*target)
        return f"_crossgl_resize_to_{name}({self.generate_expression(argument)})"

    def matrix_column(self, dtype, rows, components):
        """A column of ``rows`` components, with the fourth lane of a three-component one zero."""
        storage = self.matrix_storage_rows(rows)
        if storage != rows:
            components = [*components, self.matrix_zero_literal(dtype)]
        return f"SIMD[{dtype}, {storage}]({', '.join(components)})"

    def generate_matrix_methods(self, key):
        """The methods of a matrix structure that the program uses."""
        dtype, columns, rows = key
        methods = self.required_matrix_methods.get(key, ())
        name = self.matrix_type_name(*key)
        column_type = f"SIMD[{dtype}, {self.matrix_storage_rows(rows)}]"
        row_type = f"SIMD[{dtype}, {self.matrix_storage_rows(columns)}]"
        scalar = self.map_type(MOJO_DTYPE_INFO[dtype][0])
        fields = [f"c{column}" for column in range(columns)]
        code = ""

        def method(signature, body):
            return f"    def {signature}:\n        return {body}\n\n"

        def combined(template):
            return f"{name}({', '.join(template.format(field) for field in fields)})"

        if "transform" in methods and columns != rows:
            terms = (f"self.{field} * value[{i}]" for i, field in enumerate(fields))
            code += method(
                f"__mul__(self, value: {row_type}) -> {column_type}", " + ".join(terms)
            )
        if "transform_row" in methods:
            products = [
                " + ".join(f"value[{row}] * self.{field}[{row}]" for row in range(rows))
                for field in fields
            ]
            code += method(
                f"transform_row(self, value: {column_type}) -> {row_type}",
                self.matrix_column(dtype, columns, products),
            )
        for operator, operation in _PER_COMPONENT.items():
            if operation in methods:
                code += method(
                    f"{operation}(self, other: {name}) -> {name}",
                    combined("self.{0} " + operator + " other.{0}"),
                )
        if "component_product" in methods:
            code += method(
                f"component_product(self, other: {name}) -> {name}",
                combined("self.{0} * other.{0}"),
            )
        if "__neg__" in methods:
            code += method(f"__neg__(self) -> {name}", combined("-self.{0}"))
        if "__eq__" in methods:
            equal = (
                f"self.{field}[{row}] == other.{field}[{row}]"
                for field in fields
                for row in range(rows)
            )
            code += method(f"__eq__(self, other: {name}) -> Bool", " and ".join(equal))
        if "filled" in methods:
            column = self.matrix_column(dtype, rows, ["s"] * rows)
            code += "    @staticmethod\n"
            code += method(f"filled(s: {scalar}) -> {name}", combined(column))
        return code

    def generate_matrix_function(self, key):
        """One of the functions that :attr:`required_matrix_functions` names."""
        kind, left, right = key
        dtype, columns, rows = left
        name = self.matrix_type_name(*left)
        if kind == "resize":
            result = self.matrix_type_name(*right)
            cast = "" if dtype == right[0] else f".cast[{right[0]}]()"
            resized = ", ".join(
                self.matrix_column(
                    right[0],
                    right[2],
                    [
                        (
                            f"m.c{column}[{row}]{cast}"
                            if column < columns and row < rows
                            else "1" if column == row else "0"
                        )
                        for row in range(right[2])
                    ],
                )
                for column in range(right[1])
            )
            return (
                f"def _crossgl_resize_to_{result}(m: {name}) -> {result}:\n"
                f"    return {result}({resized})\n\n"
            )
        if kind == "product":
            result = self.matrix_type_name(dtype, right[1], rows)
            products = ", ".join(f"a * b.c{column}" for column in range(right[1]))
            return (
                f"def _crossgl_matrix_product(a: {name}, b: {self.matrix_type_name(*right)}) -> {result}:\n"
                f"    return {result}({products})\n\n"
            )
        if kind == "outer_product":
            column_type = f"SIMD[{dtype}, {self.matrix_storage_rows(rows)}]"
            row_type = f"SIMD[{dtype}, {self.matrix_storage_rows(columns)}]"
            products = ", ".join(f"c * r[{column}]" for column in range(columns))
            return (
                f"def _crossgl_matrix_outer_product_c{columns}_r{rows}(c: {column_type}, r: {row_type}) -> {name}:\n"
                f"    return {name}({products})\n\n"
            )
        if kind == "transpose":
            result = self.matrix_type_name(dtype, rows, columns)
            rows_of_m = ", ".join(
                self.matrix_column(
                    dtype, columns, [f"m.c{c}[{row}]" for c in range(columns)]
                )
                for row in range(rows)
            )
            return (
                f"def _crossgl_matrix_transpose(m: {name}) -> {result}:\n"
                f"    return {result}({rows_of_m})\n\n"
            )
        every = tuple(range(columns))
        if kind == "determinant":
            scalar = self.map_type(MOJO_DTYPE_INFO[dtype][0])
            return (
                f"def _crossgl_matrix_determinant(m: {name}) -> {scalar}:\n"
                f"    return {_minor(every, every)}\n\n"
            )
        # Cramer's rule: element (row, column) of the inverse is the cofactor (column, row) over the determinant.
        code = f"def _crossgl_matrix_inverse(m: {name}) -> {name}:\n"
        for column in every:
            cofactors = []
            for row in every:
                minor = _minor(
                    tuple(i for i in every if i != row),
                    tuple(i for i in every if i != column),
                )
                cofactors.append(f"-{minor}" if (row + column) % 2 else minor)
            code += (
                f"    var c{column} = {self.matrix_column(dtype, rows, cofactors)}\n"
            )
        determinant = " + ".join(f"m.c{i}[0] * c0[{i}]" for i in every)
        code += f"    var scale = 1.0 / ({determinant})\n"
        code += f"    return {name}({', '.join(f'c{i} * scale' for i in every)})\n\n"
        return code
