"""Matrices of ``double`` as structures of their columns, for a target without ``double``.

MSL, WGSL and GLSL ES have matrices of 32-bit and, some of them, 16-bit floating-point numbers only. A ``dmat3x2``
becomes ``struct cgl_dmat3x2 { dvec2 columns[3]; }``, which has the same bytes in a buffer, can be assigned, passed and
returned as a whole, and leaves nothing but scalars and vectors of ``double`` for :mod:`.software_doubles`. Operations
between matrices, and between a matrix and a vector or a scalar, call helper functions on the columns.

CrossGL follows GLSL (GLSL 4.60 sections 5.4.2 and 5.9): ``*`` is the product of linear algebra, the other operators work
on each element, ``==`` compares whole matrices, and ``dmat3(x)`` has ``x`` on its diagonal.
"""

from __future__ import annotations

import re

from .. import ast as A
from .hub_types import call_name
from .integer_matrices import (
    IntegerMatrixError,
    MatrixWalker,
    _named_shape,
    _Retype,
    _Shape,
    _type_shape,
    declare_matrix_helpers,
    native_matrix_shape,
)
from .rewrite import call, set_child

__all__ = ["DoubleMatrixError", "hold_double_matrices"]

_STRUCTURE = "cgl_dmat"
_COLUMNS = "columns"
_HELD = re.compile(rf"{_STRUCTURE}([2-4])x([2-4])")


class DoubleMatrixError(IntegerMatrixError):
    """An operation on a matrix of doubles that has no meaning, or whose operands have unknown types."""

    code = "project.translate.double-matrix-unsupported"


class _Columns(_Shape):
    """A matrix, vector or scalar; a matrix of doubles is a structure of its columns."""

    @property
    def is_native(self):
        return self.is_matrix and self.kind != "d"

    @property
    def structure(self):
        return f"{_STRUCTURE}{self.columns}x{self.rows}"

    @property
    def native(self):
        if self.kind == "f":
            return f"mat{self.columns}x{self.rows}"
        # Integer matrices have HLSL's names, which give the number of rows first.
        scalar = {"b": "bool", "i": "int", "u": "uint", "h": "bfloat"}[self.kind]
        return f"{scalar}{self.rows}x{self.columns}"

    @property
    def result(self):
        if not self.is_matrix:
            return self.column
        return self.native if self.is_native else self.structure

    def parameter(self, name):
        return f"{self.result} {name}"

    def at(self, name, column):
        if self.is_native:
            return f"{name}[{column}]"
        return f"{name}.{_COLUMNS}[{column}]"

    def type_node(self):
        return A.NamedType(self.structure)


def _held_shape(shape):
    return shape and _Columns(shape.kind, shape.rows, shape.columns)


def _double_shape(name):
    """The shape of the matrix of doubles called ``name``, or ``None``."""
    shape = native_matrix_shape(name)
    return _held_shape(shape) if shape is not None and shape.kind == "d" else None


class _Structures(_Retype):
    """Gives every declaration of a matrix of doubles its structure."""

    def replaced(self, node):
        shape = _held_shape(_type_shape(node))
        if shape is None or shape.kind != "d" or isinstance(node, A.ReferenceType):
            return node
        self.count += 1
        return shape.type_node()


class _DoubleMatrices(MatrixWalker):
    Shape = _Columns
    native_kinds = "f"

    def __init__(self, program, target):
        super().__init__(program, target)
        self.integers = False

    def refuse(self, reason):
        raise DoubleMatrixError(
            f"cannot write an operation on a matrix of doubles for {self.target}: {reason}",
            target=self.target,
        )

    # Shapes -----------------------------------------------------------------------------------------------------
    def type_shape(self, node):
        if isinstance(node, A.ReferenceType):
            node = node.referenced_type
        name = getattr(node, "name", None)
        held = _HELD.fullmatch(name) if isinstance(name, str) else None
        if held is not None:
            return _Columns("d", int(held[2]), int(held[1]))
        shape = _type_shape(node)
        if shape is None and isinstance(name, str):
            shape = _named_shape(name)
        return _held_shape(shape)

    def named_shape(self, name):
        return _double_shape(name) or self.type_shape(A.NamedType(name or ""))

    def matrix(self, node):
        shape = super().matrix(node)
        if shape is None and isinstance(node, A.FunctionCallNode):
            shape = self.named_shape(call_name(node))
        if shape is None and isinstance(node, A.ConstructorNode):
            shape = self.type_shape(node.constructor_type)
        return _held_shape(shape) if shape is not None and shape.is_matrix else None

    def integer(self, *nodes):
        """Whether one of ``nodes`` is a matrix of doubles, or a matrix that a double beside it converts."""
        shapes = [self.matrix(node) or self.value(node) for node in nodes]
        known = [shape for shape in shapes if shape is not None]
        return any(shape.is_matrix for shape in known) and any(
            shape.kind == "d" for shape in known
        )

    # Rewriting --------------------------------------------------------------------------------------------------
    def rewritten(self, node):
        if isinstance(node, A.ArrayAccessNode):
            shape = self.matrix(node.array)
            if shape is not None and shape.kind == "d":
                columns = A.MemberAccessNode(node.array, _COLUMNS)
                set_child(node, "array", None, columns)
            return node
        if isinstance(node, A.ConstructorNode):
            shape = self.type_shape(node.constructor_type)
            if shape is not None and "d" in (
                shape.kind,
                *(held.kind for held in map(self.matrix, node.arguments) if held),
            ):
                return self.made(node, shape, node.arguments)
            return node
        return super().rewritten(node)

    def call(self, node):
        name = call_name(node)
        arguments = node.arguments or []
        if name in self.scope.functions:
            return super().call(node)
        if name in self.scope.structs:
            members = list(self.scope.structs[name].values())
            for index, (argument, member) in enumerate(zip(arguments, members)):
                wanted = self.type_shape(member)
                if wanted is not None:
                    arguments[index] = self.converted(argument, wanted)
            return node
        shape = self.named_shape(name)
        if shape is None:
            shape = _held_shape(native_matrix_shape(name))
        if shape is not None:
            shapes = [self.matrix(argument) for argument in arguments]
            if shape.kind != "d" and not any(s and s.kind == "d" for s in shapes):
                return node
            return self.made(node, shape, arguments)
        if name == "outerProduct" and len(arguments) == 2:
            return self.outer_product(node, arguments)
        if name in ("determinant", "inverse") and self.integer(*arguments):
            return self.inverted(name, self.matrix(arguments[0]), arguments)
        return super().call(node)

    def made(self, node, shape, arguments):
        """The constructor of a matrix; one scalar fills the diagonal."""
        if len(arguments) != 1:
            return self.constructed(shape, arguments)
        given = self.matrix(arguments[0]) or self.shape(arguments[0], call_name(node))
        if not given.is_matrix and given.rows > 1:
            return self.constructed(shape, arguments)
        if given.is_matrix and given.same_size(shape) and given.kind == shape.kind:
            return arguments[0]
        zero, one = ("0.0", "1.0") if shape.kind in "fd" else ("0", "1")
        scalar = shape.scalar().column
        columns = []
        for column in range(shape.columns):
            lanes = []
            for row in range(shape.rows):
                if not given.is_matrix:
                    lanes.append(f"{scalar}(a)" if row == column else zero)
                elif column < given.columns and row < given.rows:
                    lanes.append(f"{scalar}({given.element('a', column, row)})")
                else:
                    lanes.append(one if row == column else zero)
            columns.append(f"{shape.column}({', '.join(lanes)})")
        return self.helper(f"to_{shape.tag}", shape, [given], columns, arguments)

    def constructed(self, shape, arguments):
        value = super().constructed(shape, arguments)
        if not isinstance(value, A.ArrayLiteralNode):
            return value
        return call(shape.structure if shape.kind == "d" else shape.native, [value])

    def cast(self, node, shape, wanted):
        return self.made(A.FunctionCallNode(wanted.result, [node]), wanted, [node])

    def binary(self, node, op, left, right):
        if op in ("==", "!=") and self.integer(left, right):
            shapes = [self.shape(left, op), self.shape(right, op)]
            size = self.common_size(op, *shapes).with_kind("d")
            equal = [
                f"all(equal({self.column(shapes[0], 'a', index, size)}, {self.column(shapes[1], 'b', index, size)}))"
                for index in range(size.columns)
            ]
            same = self.helper(
                "same", _Columns("b"), shapes, [" && ".join(equal)], [left, right]
            )
            return same if op == "==" else A.UnaryOpNode("!", same)
        return super().binary(node, op, left, right)

    def outer_product(self, node, arguments):
        column, row = (self.shape(argument, "outerProduct") for argument in arguments)
        if "d" not in (column.kind, row.kind):
            return node
        result = _Columns("d", column.rows, row.rows)
        columns = [
            f"{self.column(column, 'a', 0, _Columns('d', column.rows))} * double({row.element('b', 0, index)})"
            for index in range(row.rows)
        ]
        return self.helper("outer", result, [column, row], columns, arguments)

    def inverted(self, name, shape, arguments):
        """``determinant`` or ``inverse``, from the cofactors."""
        size = shape.columns
        if size != shape.rows:
            self.refuse(f"'{name}' takes a square matrix, not a {shape.tag} one")
        steps, rows, determinant = _COFACTORS[size]
        element = re.compile(r"\bm(\d)(\d)\b")

        def text(line):
            return element.sub(
                lambda match: shape.element("a", int(match[1]), int(match[2])), line
            )

        steps = [text(step) for step in steps]
        if name == "determinant":
            return self.helper(
                name, _Columns("d"), [shape], [text(determinant)], arguments, steps
            )
        steps.append(f"double cgl_determinant = {text(determinant)};")
        columns = [
            f"dvec{size}({', '.join(map(text, row))}) / cgl_determinant" for row in rows
        ]
        return self.helper(name, shape, [shape], columns, arguments, steps)


# For each size: the products that several cofactors share, the columns of the matrix of cofactors with ``m21`` for the
# second element of the third column, and the determinant.
_COFACTORS = {
    2: ([], [["m11", "-m01"], ["-m10", "m00"]], "m00 * m11 - m10 * m01"),
    3: (
        [
            "double cgl_c0 = m11 * m22 - m21 * m12;",
            "double cgl_c1 = m21 * m02 - m01 * m22;",
            "double cgl_c2 = m01 * m12 - m11 * m02;",
        ],
        [
            ["cgl_c0", "cgl_c1", "cgl_c2"],
            ["m20 * m12 - m10 * m22", "m00 * m22 - m20 * m02", "m10 * m02 - m00 * m12"],
            ["m10 * m21 - m20 * m11", "m20 * m01 - m00 * m21", "m00 * m11 - m10 * m01"],
        ],
        "m00 * cgl_c0 + m10 * cgl_c1 + m20 * cgl_c2",
    ),
    4: (
        [
            "double cgl_s0 = m00 * m11 - m10 * m01;",
            "double cgl_s1 = m00 * m12 - m10 * m02;",
            "double cgl_s2 = m00 * m13 - m10 * m03;",
            "double cgl_s3 = m01 * m12 - m11 * m02;",
            "double cgl_s4 = m01 * m13 - m11 * m03;",
            "double cgl_s5 = m02 * m13 - m12 * m03;",
            "double cgl_c0 = m20 * m31 - m30 * m21;",
            "double cgl_c1 = m20 * m32 - m30 * m22;",
            "double cgl_c2 = m20 * m33 - m30 * m23;",
            "double cgl_c3 = m21 * m32 - m31 * m22;",
            "double cgl_c4 = m21 * m33 - m31 * m23;",
            "double cgl_c5 = m22 * m33 - m32 * m23;",
        ],
        [
            [
                "m11 * cgl_c5 - m12 * cgl_c4 + m13 * cgl_c3",
                "m02 * cgl_c4 - m01 * cgl_c5 - m03 * cgl_c3",
                "m31 * cgl_s5 - m32 * cgl_s4 + m33 * cgl_s3",
                "m22 * cgl_s4 - m21 * cgl_s5 - m23 * cgl_s3",
            ],
            [
                "m12 * cgl_c2 - m10 * cgl_c5 - m13 * cgl_c1",
                "m00 * cgl_c5 - m02 * cgl_c2 + m03 * cgl_c1",
                "m32 * cgl_s2 - m30 * cgl_s5 - m33 * cgl_s1",
                "m20 * cgl_s5 - m22 * cgl_s2 + m23 * cgl_s1",
            ],
            [
                "m10 * cgl_c4 - m11 * cgl_c2 + m13 * cgl_c0",
                "m01 * cgl_c2 - m00 * cgl_c4 - m03 * cgl_c0",
                "m30 * cgl_s4 - m31 * cgl_s2 + m33 * cgl_s0",
                "m21 * cgl_s2 - m20 * cgl_s4 - m23 * cgl_s0",
            ],
            [
                "m11 * cgl_c1 - m10 * cgl_c3 - m12 * cgl_c0",
                "m00 * cgl_c3 - m01 * cgl_c1 + m02 * cgl_c0",
                "m31 * cgl_s1 - m30 * cgl_s3 - m32 * cgl_s0",
                "m20 * cgl_s3 - m21 * cgl_s1 + m22 * cgl_s0",
            ],
        ],
        "cgl_s0 * cgl_c5 - cgl_s1 * cgl_c4 + cgl_s2 * cgl_c3 + cgl_s3 * cgl_c2 - cgl_s4 * cgl_c1 + cgl_s5 * cgl_c0",
    ),
}


def _structure(columns, rows):
    count = A.LiteralNode(columns, A.PrimitiveType("int"))
    held = A.ArrayType(A.VectorType(A.PrimitiveType("double"), rows), count)
    return A.StructNode(
        f"{_STRUCTURE}{columns}x{rows}", [A.StructMemberNode(_COLUMNS, held)]
    )


def _is_double_matrix(node):
    shape = _type_shape(node)
    return shape is not None and shape.kind == "d"


def _used_structures(program):
    """The structures that a type, a constructor or a function name of ``program`` mentions."""
    names = set()
    for node in program.walk():
        name = getattr(node, "name", None)
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
        if isinstance(name, str) and _HELD.fullmatch(name):
            names.add(name)
    return names


def hold_double_matrices(program, target) -> bool:
    """Write the matrices of doubles of ``program`` as structures of columns; return whether it had any."""
    if not any(
        _is_double_matrix(node)
        or (isinstance(node, A.FunctionCallNode) and _double_shape(call_name(node)))
        for node in program.walk()
    ):
        return False
    _Structures().visit(program)
    sizes = [(columns, rows) for columns in (2, 3, 4) for rows in (2, 3, 4)]
    structures = [_structure(*size) for size in sizes]
    program.structs[0:0] = structures
    walker = _DoubleMatrices(program, target)
    for constant in getattr(program, "constants", None) or []:
        walker.constant(constant, "const_type", "value")
    for variable in getattr(program, "global_variables", None) or []:
        walker.constant(variable, "var_type", "initial_value")
    walker.run_program()
    declare_matrix_helpers(program, walker)
    unused = {id(structure) for structure in structures}
    program.structs[:] = [node for node in program.structs if id(node) not in unused]
    used = _used_structures(program)
    program.structs[0:0] = [node for node in structures if node.name in used]
    return True
