"""The matrix structures and functions that CUDA and HIP output define.

Neither CUDA nor HIP has matrix types, so the output declares ``floatCxR`` and ``doubleCxR`` structures (C columns of
R components, stored column by column like CrossGL's ``matCxR``) with GLSL's operators (GLSL 4.60 section 5.9): the
linear algebra products, and sums, differences, scalar products and quotients component by component.

The generators write :data:`MATRIX_HELPERS_MARKER` where the definitions belong, and :func:`insert_matrix_helpers`
replaces it with those that the finished program needs: the types it names, the types of their products and
transposes, and the functions it calls. A program without matrices gets none of them.
"""

from __future__ import annotations

import re
from itertools import product

from .cuda_subscripts import matrix_column_members, matrix_column_view_helpers

__all__ = [
    "MATRIX_FUNCTION_NAMES",
    "MATRIX_HELPERS_MARKER",
    "insert_matrix_helpers",
    "matrix_type_helpers",
]

MATRIX_HELPERS_MARKER = "// CrossGL matrix value helpers"
# The functions of this module that a program calls by their CrossGL name.
MATRIX_FUNCTION_NAMES = frozenset(
    {"determinant", "inverse", "matrixCompMult", "outerProduct", "transpose"}
)

_COMPONENTS = ("x", "y", "z", "w")
_SIZES = (2, 3, 4)
_MATRIX_NAME = re.compile(r"\b(float|double)([234])x([234])\b")
_CALL = re.compile(rf"\b({'|'.join(sorted(MATRIX_FUNCTION_NAMES))})\s*\(")

# Operators GLSL defines component by component beside those of the structures. ``typename Matrix::CGL_SCALAR`` is not
# deduced, so a scalar operand converts as it does for a function argument, and only matrices have the member.
_COMPONENTWISE_OPERATORS = """\
template <typename Matrix>
__host__ __device__ inline Matrix& operator+=(Matrix& lhs, typename Matrix::CGL_SCALAR rhs) {
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { lhs.m[i] += rhs; }
    return lhs;
}
template <typename Matrix>
__host__ __device__ inline Matrix& operator-=(Matrix& lhs, typename Matrix::CGL_SCALAR rhs) {
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { lhs.m[i] -= rhs; }
    return lhs;
}
template <typename Matrix, typename = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix& operator/=(Matrix& lhs, const Matrix& rhs) {
    const Matrix divisor(rhs);
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { lhs.m[i] /= divisor.m[i]; }
    return lhs;
}
template <typename Matrix>
__host__ __device__ inline Matrix operator+(Matrix lhs, typename Matrix::CGL_SCALAR rhs) { return lhs += rhs; }
template <typename Matrix>
__host__ __device__ inline Matrix operator+(typename Matrix::CGL_SCALAR lhs, Matrix rhs) { return rhs += lhs; }
template <typename Matrix>
__host__ __device__ inline Matrix operator-(Matrix lhs, typename Matrix::CGL_SCALAR rhs) { return lhs -= rhs; }
template <typename Matrix>
__host__ __device__ inline Matrix operator-(typename Matrix::CGL_SCALAR lhs, Matrix rhs) {
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { rhs.m[i] = lhs - rhs.m[i]; }
    return rhs;
}
template <typename Matrix, typename = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix operator/(Matrix lhs, const Matrix& rhs) { return lhs /= rhs; }
template <typename Matrix>
__host__ __device__ inline Matrix operator/(typename Matrix::CGL_SCALAR lhs, Matrix rhs) {
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { rhs.m[i] = lhs / rhs.m[i]; }
    return rhs;
}
template <typename Matrix, typename Scalar = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix& operator++(Matrix& value) { return value += Scalar(1); }
template <typename Matrix, typename Scalar = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix& operator--(Matrix& value) { return value -= Scalar(1); }
template <typename Matrix, typename Scalar = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix operator++(Matrix& value, int) {
    const Matrix prior(value);
    value += Scalar(1);
    return prior;
}
template <typename Matrix, typename Scalar = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix operator--(Matrix& value, int) {
    const Matrix prior(value);
    value -= Scalar(1);
    return prior;
}
template <typename Matrix, typename = typename Matrix::CGL_SCALAR>
__host__ __device__ inline bool operator==(const Matrix& lhs, const Matrix& rhs) {
    bool equal = true;
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { equal = equal && lhs.m[i] == rhs.m[i]; }
    return equal;
}
template <typename Matrix, typename = typename Matrix::CGL_SCALAR>
__host__ __device__ inline bool operator!=(const Matrix& lhs, const Matrix& rhs) { return !(lhs == rhs); }
"""
_COMPONENTWISE_PRODUCT = """\
template <typename Matrix, typename = typename Matrix::CGL_SCALAR>
__host__ __device__ inline Matrix matrixCompMult(Matrix lhs, const Matrix& rhs) {
    for (int i = 0; i < Matrix::CGL_COLUMNS * Matrix::CGL_ROWS; ++i) { lhs.m[i] *= rhs.m[i]; }
    return lhs;
}
"""


def _name(shape):
    scalar, columns, rows = shape
    return f"{scalar}{columns}x{rows}"


def _vector(scalar, args):
    return f"make_{scalar}{len(args)}({', '.join(args)})"


def _structure(shape):
    """The structure of a matrix type and its product with a scalar on the left."""
    scalar, columns, rows = shape
    name = _name(shape)
    count = columns * rows
    params = ", ".join(f"{scalar} v{i}" for i in range(count))
    values = ", ".join(f"v{i}" for i in range(count))
    zero, one = f"{scalar}(0)", f"{scalar}(1)"

    def each(pattern):
        return ", ".join(pattern.format(i=i) for i in range(count))

    column_params = ", ".join(f"{scalar}{rows} c{column}" for column in range(columns))
    column_assignments = " ".join(
        f"m[{column * rows + row}] = c{column}.{_COMPONENTS[row]};"
        for column in range(columns)
        for row in range(rows)
    )
    lines = [
        f"struct {name} {{",
        f"    typedef {scalar} CGL_SCALAR;",
        f"    {scalar} m[{count}];",
        f"    static const int CGL_COLUMNS = {columns};",
        f"    static const int CGL_ROWS = {rows};",
        f"    __host__ __device__ {name}() {{ }}",
        f"    __host__ __device__ explicit {name}({scalar} diagonal) {{",
        f"        for (int i = 0; i < {count}; ++i) {{ m[i] = {zero}; }}",
        *(
            f"        m[{index * rows + index}] = diagonal;"
            for index in range(min(columns, rows))
        ),
        "    }",
        f"    __host__ __device__ {name}({column_params}) {{ {column_assignments} }}",
        (
            "    template <typename Matrix, typename = decltype(Matrix::CGL_COLUMNS), "
            "typename = decltype(Matrix::CGL_ROWS)>"
        ),
        f"    __host__ __device__ explicit {name}(const Matrix& source) {{",
        f"        for (int i = 0; i < {count}; ++i) {{ m[i] = {zero}; }}",
        f"        for (int column = 0; column < {columns}; ++column) {{",
        f"            for (int row = 0; row < {rows}; ++row) {{",
        "                if (column < Matrix::CGL_COLUMNS && row < Matrix::CGL_ROWS) {",
        f"                    m[column * {rows} + row] = source.m[column * Matrix::CGL_ROWS + row];",
        "                } else if (column == row) {",
        f"                    m[column * {rows} + row] = {one};",
        "                }",
        "            }",
        "        }",
        "    }",
        # constexpr, so that a file-scope __device__ matrix constant is statically initialized.
        f"    __host__ __device__ constexpr {name}({params}) : m{{{values}}} {{ }}",
        *matrix_column_members(scalar, columns, rows),
    ]
    for operator, parameter, pattern in (
        ("+", f"const {name}& rhs", "m[{i}] + rhs.m[{i}]"),
        ("-", f"const {name}& rhs", "m[{i}] - rhs.m[{i}]"),
        ("-", "", "-m[{i}]"),
        ("*", f"{scalar} rhs", "m[{i}] * rhs"),
        ("/", f"{scalar} rhs", "m[{i}] / rhs"),
    ):
        lines += [
            f"    __host__ __device__ {name} operator{operator}({parameter}) const {{",
            f"        return {name}({each(pattern)});",
            "    }",
        ]
    for operator, parameter in (
        ("+", f"const {name}& rhs"),
        ("-", f"const {name}& rhs"),
        ("*", f"{scalar} rhs"),
        ("/", f"{scalar} rhs"),
    ):
        lines += [
            f"    __host__ __device__ {name}& operator{operator}=({parameter}) {{",
            f"        *this = *this {operator} rhs;",
            "        return *this;",
            "    }",
        ]
    return [
        *lines,
        "};",
        "",
        f"__host__ __device__ inline {name} operator*({scalar} lhs, const {name}& rhs) {{",
        "    return rhs * lhs;",
        "}",
        "",
    ]


def _function(result, name, parameters, value):
    return [
        f"__host__ __device__ inline {result} {name}({', '.join(parameters)}) {{",
        f"    return {value};",
        "}",
        "",
    ]


def _transpose(shape):
    scalar, columns, rows = shape
    result = _name((scalar, rows, columns))
    values = [
        f"value.m[{row * rows + column}]"
        for column in range(rows)
        for row in range(columns)
    ]
    parameter = f"const {_name(shape)}& value"
    return _function(result, "transpose", [parameter], f"{result}({', '.join(values)})")


def _outer_product(shape):
    """``outerProduct(c, r)``: column ``i`` is ``c * r[i]`` (GLSL 4.60 section 8.6)."""
    scalar, columns, rows = shape
    values = [
        f"column.{_COMPONENTS[row]} * row.{_COMPONENTS[column]}"
        for column in range(columns)
        for row in range(rows)
    ]
    parameters = [f"const {scalar}{rows}& column", f"const {scalar}{columns}& row"]
    name = _name(shape)
    return _function(name, "outerProduct", parameters, f"{name}({', '.join(values)})")


def _determinant(shape):
    scalar, size, _rows = shape

    def minor(first, second, *rows):
        """The determinant of rows ``rows`` of two columns."""
        a, b = (first * size + row for row in rows)
        c, d = (second * size + row for row in rows)
        return f"(m[{a}] * m[{d}] - m[{b}] * m[{c}])"

    if size == 2:
        value = minor(0, 1, 0, 1)
    elif size == 3:
        value = (
            f"m[0] * {minor(1, 2, 1, 2)} - m[1] * {minor(1, 2, 0, 2)} + "
            f"m[2] * {minor(1, 2, 0, 1)}"
        )
    else:
        # Laplace expansion along the first two columns.
        terms = (
            ("", (0, 1), (2, 3)),
            (" - ", (0, 2), (1, 3)),
            (" + ", (0, 3), (1, 2)),
            (" + ", (1, 2), (0, 3)),
            (" - ", (1, 3), (0, 2)),
            (" + ", (2, 3), (0, 1)),
        )
        value = "".join(
            f"{sign}{minor(0, 1, *upper)} * {minor(2, 3, *lower)}"
            for sign, upper, lower in terms
        )
    return [
        f"__host__ __device__ inline {scalar} determinant(const {_name(shape)}& value) {{",
        f"    const {scalar}* m = value.m;",
        f"    return {value};",
        "}",
        "",
    ]


def _inverse(shape):
    """Gauss-Jordan elimination with partial pivoting; a singular matrix stops at the first zero pivot."""
    scalar, size, _rows = shape
    name, zero = _name(shape), f"{scalar}(0)"
    text = f"""\
__host__ __device__ inline {name} inverse(const {name}& value) {{
    {name} a(value);
    {name} result({scalar}(1));
    for (int column = 0; column < {size}; ++column) {{
        int pivot_row = column;
        {scalar} pivot_value = a.m[column * {size} + column];
        {scalar} pivot_abs = pivot_value < {zero} ? -pivot_value : pivot_value;
        for (int row = column + 1; row < {size}; ++row) {{
            {scalar} candidate_value = a.m[column * {size} + row];
            {scalar} candidate_abs = candidate_value < {zero} ? -candidate_value : candidate_value;
            if (candidate_abs > pivot_abs) {{
                pivot_abs = candidate_abs;
                pivot_row = row;
            }}
        }}
        if (pivot_abs == {zero}) {{
            return result;
        }}
        if (pivot_row != column) {{
            for (int c = 0; c < {size}; ++c) {{
                {scalar} tmp = a.m[c * {size} + column];
                a.m[c * {size} + column] = a.m[c * {size} + pivot_row];
                a.m[c * {size} + pivot_row] = tmp;
                tmp = result.m[c * {size} + column];
                result.m[c * {size} + column] = result.m[c * {size} + pivot_row];
                result.m[c * {size} + pivot_row] = tmp;
            }}
        }}
        {scalar} pivot = a.m[column * {size} + column];
        for (int c = 0; c < {size}; ++c) {{
            a.m[c * {size} + column] /= pivot;
            result.m[c * {size} + column] /= pivot;
        }}
        for (int row = 0; row < {size}; ++row) {{
            if (row == column) {{
                continue;
            }}
            {scalar} factor = a.m[column * {size} + row];
            for (int c = 0; c < {size}; ++c) {{
                a.m[c * {size} + row] -= factor * a.m[c * {size} + column];
                result.m[c * {size} + row] -= factor * result.m[c * {size} + column];
            }}
        }}
    }}
    return result;
}}
"""
    return [*text.splitlines(), ""]


def _matrix_vector_products(shape):
    scalar, columns, rows = shape
    name = _name(shape)
    by_row = [
        " + ".join(
            f"lhs.m[{column * rows + row}] * rhs.{_COMPONENTS[column]}"
            for column in range(columns)
        )
        for row in range(rows)
    ]
    by_column = [
        " + ".join(
            f"lhs.{_COMPONENTS[row]} * rhs.m[{column * rows + row}]"
            for row in range(rows)
        )
        for column in range(columns)
    ]
    return [
        *_function(
            f"{scalar}{rows}",
            "operator*",
            [f"const {name}& lhs", f"const {scalar}{columns}& rhs"],
            _vector(scalar, by_row),
        ),
        *_function(
            f"{scalar}{columns}",
            "operator*",
            [f"const {scalar}{rows}& lhs", f"const {name}& rhs"],
            _vector(scalar, by_column),
        ),
    ]


def _product_shape(left, right):
    """The type of ``left * right``, or ``None`` when GLSL does not define that product."""
    if left[0] != right[0] or left[1] != right[2]:
        return None
    return left[0], right[1], left[2]


def _matrix_product(left, right):
    result = _product_shape(left, right)
    shared, rows = left[1], left[2]
    values = [
        " + ".join(
            f"lhs.m[{k * rows + row}] * rhs.m[{column * shared + k}]"
            for k in range(shared)
        )
        for column in range(result[1])
        for row in range(rows)
    ]
    return _function(
        _name(result),
        "operator*",
        [f"const {_name(left)}& lhs", f"const {_name(right)}& rhs"],
        f"{_name(result)}({', '.join(values)})",
    )


def _used_shapes(shapes, functions):
    """``shapes`` with the types of the transposes and products that a program can form from them."""
    shapes = set(shapes)
    while True:
        formed = {
            _product_shape(left, right) for left, right in product(shapes, repeat=2)
        }
        if "transpose" in functions:
            formed |= {(scalar, rows, columns) for scalar, columns, rows in shapes}
        formed.discard(None)
        if formed <= shapes:
            order = {"float": 0, "double": 1}
            return sorted(shapes, key=lambda shape: (order[shape[0]], shape[1:]))
        shapes |= formed


def matrix_type_helpers(shapes=None, functions=MATRIX_FUNCTION_NAMES):
    """The definitions of the ``(scalar, columns, rows)`` types ``shapes`` (every type by default) and of those of the
    matrix functions ``functions`` that take them."""
    if shapes is None:
        shapes = product(("float", "double"), _SIZES, _SIZES)
    shapes = _used_shapes(shapes, functions)
    lines = matrix_column_view_helpers(
        sorted({(shape[0], shape[2]) for shape in shapes})
    )
    lines.append(MATRIX_HELPERS_MARKER)
    for shape in shapes:
        lines += _structure(shape)
    lines += [*_COMPONENTWISE_OPERATORS.splitlines(), ""]
    if "matrixCompMult" in functions:
        lines += [*_COMPONENTWISE_PRODUCT.splitlines(), ""]
    for shape in shapes:
        if "transpose" in functions:
            lines += _transpose(shape)
        if "outerProduct" in functions:
            lines += _outer_product(shape)
        if shape[1] == shape[2] and "determinant" in functions:
            lines += _determinant(shape)
        if shape[1] == shape[2] and "inverse" in functions:
            lines += _inverse(shape)
        lines += _matrix_vector_products(shape)
    for left, right in product(shapes, repeat=2):
        if _product_shape(left, right) is not None:
            lines += _matrix_product(left, right)
    return "\n".join(lines)


def insert_matrix_helpers(text):
    """``text`` with its :data:`MATRIX_HELPERS_MARKER` line replaced by the definitions the program needs."""
    before, marker, after = text.partition(f"{MATRIX_HELPERS_MARKER}\n")
    if not marker:
        return text
    program = before + after
    functions = frozenset(_CALL.findall(program))
    shapes = {
        (scalar, int(columns), int(rows))
        for scalar, columns, rows in _MATRIX_NAME.findall(program)
    }
    if "outerProduct" in functions:
        # The program need not name the type of an outer product that another expression takes.
        scalars = {shape[0] for shape in shapes} or {"float", "double"}
        shapes |= set(product(scalars, _SIZES, _SIZES))
    if not shapes:
        return before + after.removeprefix("\n")
    return f"{before}{matrix_type_helpers(shapes, functions)}\n{after}"
