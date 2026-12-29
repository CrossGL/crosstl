"""CUDA warp matrix products using the inputs each lane needs.

A CUDA warp is 32 successive local invocations, whatever the target's subgroup
size. The 16x16, 8x32 and 32x8 results all have 256 elements. Assign element
``e`` in row-major order to lane ``e % 32``. Every lane then computes eight rows
of one column. It needs eight rows of A, one column of B and eight accumulators.

The CUDA fragment's internal representation is architecture dependent. This
applies only to whole fragments, with no access to an individual lane's elements.
"""

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from .memory_places import literal_int
from .subgroup_matrices import Matrices, MatrixFunction, matrix_of, statements_of

__all__ = ["lower_warp_matrices"]

_LENGTH = {"matrix_a": 8 * 16, "matrix_b": 16, "accumulator": 8}
_WIDTHS = (8, 16, 32)
_OPERATIONS = frozenset({"fill", "load", "multiply_accumulate", "store"})


def _supported(matrix):
    if (
        matrix.fragment_provenance != "cuda_wmma"
        or matrix.scope != "subgroup"
        or matrix.layout != matrix.UNSPECIFIED_FRAGMENT_CONTRACT
        or literal_int(matrix.subgroup_size) != 32
        or matrix.elements_per_lane is not None
        or matrix.fragment_layout is not None
        or matrix.fragment_mapping is not None
        or matrix.fragment_mapping_provenance is not None
        or matrix.spirv_variant is not None
    ):
        return False
    rows, cols = literal_int(matrix.rows), literal_int(matrix.cols)
    component = getattr(matrix.element_type, "name", None)
    if matrix.use == "accumulator":
        return (
            component in {"float", "f32"}
            and rows in _WIDTHS
            and cols in _WIDTHS
            and rows * cols == 256
        )
    if component not in {"f16", "half", "float16_t", "bfloat16"}:
        return False
    return (matrix.use == "matrix_a" and rows in _WIDTHS and cols == 16) or (
        matrix.use == "matrix_b" and rows == 16 and cols in _WIDTHS
    )


class _WarpMatrices(Matrices):
    def structure(self, matrix):
        name = f"cgl_wmma_{matrix.use}_{matrix.element_type.name}_{matrix.rows}x{matrix.cols}"
        self.structures.setdefault(name, (matrix.element_type, _LENGTH[matrix.use]))
        return name

    def rewrite(self, function):
        _WarpFunction(self, function).run()


class _WarpFunction(MatrixFunction):
    def run(self):
        self.take_out(self.function.body)
        for operation in self.operations:
            operation.block.statements[:] = self.write(operation)

    def write(self, operation):
        result = operation.result
        element, rows, cols = self.matrix(result)
        role = matrix_of(self.type_of(result)).use
        head = f"for (uint $e = 0u; $e < {_LENGTH[role]}u; $e += 1u)"
        if operation.name == "fill":
            return statements_of(
                f"{element} $v = {element}($V); {head} {{ $D.elements[$e] = $v; }}",
                {"V": operation.arguments[0], "D": result},
            )
        if operation.name in {"load", "store"}:
            # Each warp tile has N columns. The outputs owned by a lane differ
            # by 32/N rows, starting at lane/N. A has K=16 elements per row.
            lane = "(gl_LocalInvocationIndex & 31u)"
            if role == "matrix_a":
                width = 256 // rows
                row = f"({lane} / {width}u + ($e / 16u) * {32 // width}u)"
                column = "($e % 16u)"
            elif role == "matrix_b":
                row = "$e"
                column = f"({lane} % {cols}u)"
            else:
                row = f"({lane} / {cols}u + $e * {32 // cols}u)"
                column = f"({lane} % {cols}u)"
            return self.transfer(operation, head, row, column)
        factors = operation.matrices
        a, b, c = (factors[letter] for letter in "ABC")
        left, right, addend = self.matrix(a), self.matrix(b), self.matrix(c)
        if (
            role != "accumulator"
            or [matrix_of(self.type_of(x)).use for x in (a, b, c)]
            != ["matrix_a", "matrix_b", "accumulator"]
            or left[1:] != (rows, 16)
            or right != (left[0], 16, cols)
            or addend != (element, rows, cols)
        ):
            self.refuse("a CUDA warp matrix product with incompatible fragments")
        return statements_of(
            f"""
            {head} {{
                float $sum = $C.elements[$e];
                for (uint $k = 0u; $k < 16u; $k += 1u) {{
                    $sum += float($A.elements[$e * 16u + $k]) * float($B.elements[$k]);
                }}
                $D.elements[$e] = $sum;
            }}
            """,
            {"D": result, **factors},
        )


def lower_warp_matrices(program, target):
    """Only lower programs whose matrix operations all have the CUDA warp contract."""
    found = False
    for value in walk_ast_values(program):
        if isinstance(value, A.CooperativeMatrixType):
            if not _supported(value):
                return
            found = True
        elif (
            isinstance(value, A.CooperativeMatrixOpNode)
            and value.operation not in _OPERATIONS
        ):
            return
    if found:
        _WarpMatrices(program, target).run()
