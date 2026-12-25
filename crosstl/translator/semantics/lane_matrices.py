"""Subgroup matrices whose elements a program reads lane by lane (MSL's ``thread_elements()``), for targets without them.

A Metal SIMD-group has 32 lanes, and each holds two elements of a ``simdgroup_matrix<T, 8, 8>``. Metal does not document
which, but Apple GPUs use one mapping, on which programs rely: llama.cpp's ``mul_mv_mma`` kernels compute it, and an
Apple M2 Max reports it for cooperative tensors (:mod:`crosstl.backend.Metal.mpp_matmul2d`). With the five bits ``edcba``
of a lane's index, ``e`` the highest, the lane holds the elements of row ``ecb`` in the columns ``da0`` and ``da1``. The
project option ``cooperative_matrix_fragment_mapping = "tile_4x4_row_pair"`` names the same mapping.

:func:`lower_lane_matrices` makes such a matrix the vector of the lane's two elements::

    m.thread_elements()[i]                            m[i]
    simdgroup_load(m, src, stride);                   m = src[row * stride + column + (0, 1)];
    simdgroup_multiply_accumulate(d, a, b, c);        s = c; for (k = 0; k < 4; k += 1) {
                                                          l = a of the lane with (row, 2 * k);
                                                          s += l.x * b of the lane with (2 * k, column);
                                                          s += l.y * b of the lane with (2 * k + 1, column); }
                                                      d = s;

Every lane takes part in a product, as on Metal. Sums of products are computed in ``float`` and rounded once to the
element type of the result.

The mapping needs subgroups of exactly 32 lanes, so a compute entry point that uses such matrices is marked
``@ WaveSize(32)``: the host asks for the width where the target can state it, and the shader does nothing on a device
that runs it with another one.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from .declaration_scopes import declared_names, read_names
from .hub_types import call_name
from .memory_places import literal_int
from .required_wave_sizes import lower_required_wave_sizes
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import parameter_type, program_stages
from .subgroup_matrices import (
    Matrices,
    MatrixFunction,
    is_native,
    matrices_can_be_written,
    matrix_functions,
    matrix_of,
    reads_lanes,
    statements_of,
)

__all__ = ["lower_lane_matrices"]

_LANES = 32
_MAPPINGS = (None, "tile_4x4_row_pair")
_SIZE = 8
_VECTORS = {
    **dict.fromkeys(("half", "float16", "float16_t"), "f16vec2"),
    **dict.fromkeys(("bfloat", "bfloat16", "bfloat16_t"), "bfloat16vec2"),
}
_ELEMENTWISE = {
    "elementwise_add": "+",
    "elementwise_subtract": "-",
    "elementwise_multiply": "*",
}
_COORDINATES = """
    uint $lane = WaveGetLaneIndex();
    uint $row = (($lane & 16u) >> 2u) | (($lane >> 1u) & 3u);
    uint $column = (($lane & 8u) >> 1u) | (($lane & 1u) << 1u);
"""


class _LaneMatrices(Matrices):
    """Rewrites a program whose matrices are vectors of the elements that a lane holds."""

    def run(self):
        self.separate_overloads()
        super().run()

    def separate_overloads(self):
        """Give the overloads that take matrices a name of their own.

        ``mma(vec2& d, vec2 a)`` beside ``mma(matrix& d, matrix a)`` would be one function declared twice.
        """
        functions = matrix_functions(self.program)
        overloads = {}
        for function in functions:
            taken = tuple(
                matrix_of(parameter_type(parameter)) is not None
                for parameter in function.parameters or []
            )
            overloads.setdefault(function.name, {}).setdefault(taken, []).append(
                function
            )
        used = read_names(self.program) | declared_names(self.program)
        renamed = {}
        for name, forms in overloads.items():
            for taken in forms if len(forms) > 1 else ():
                if any(taken):
                    new = f"{name}_matrix"
                    while new in used:
                        new += "_"
                    used.add(new)
                    renamed[name, taken] = new
        names = {name for name, _taken in renamed}
        for function in functions if names else ():
            types = MatrixFunction(self, function)
            for node in walk_ast_values(function.body):
                if isinstance(node, A.FunctionCallNode) and call_name(node) in names:
                    taken = tuple(map(types.is_matrix, node.arguments))
                    new = renamed.get((call_name(node), taken))
                    if new is not None:
                        node.function = A.IdentifierNode(new)
        for (name, taken), new in renamed.items():
            for function in overloads[name][taken]:
                function.name = new
                self.functions[new] = function.return_type

    def representation(self, matrix):
        element = str(getattr(matrix.element_type, "name", matrix.element_type))
        name = _VECTORS.get(element)
        return A.NamedType(name) if name else A.VectorType(matrix.element_type, 2)

    def rewrite(self, function):
        _index_elements(function.body)
        _LaneFunction(self, function).run()


def _index_elements(node):
    """Write ``cooperative_matrix_element(m, i)`` under ``node`` as ``m[i]``."""
    for name, key in child_slot_list(node):
        child = get_child(node, name, key)
        _index_elements(child)
        if (
            isinstance(child, A.CooperativeMatrixOpNode)
            and child.operation == "element"
        ):
            set_child(node, name, key, A.ArrayAccessNode(*child.arguments))


class _LaneFunction(MatrixFunction):
    """Rewrites one function."""

    def run(self):
        self.take_out(self.function.body)
        for operation in self.operations:
            operation.block.statements[:] = self.steps(operation)
        located = {"load", "store", "diagonal", "multiply", "multiply_accumulate"}
        if any(operation.name in located for operation in self.operations):
            self.function.body.statements[:0] = statements_of(_COORDINATES)

    def steps(self, operation):
        """The statements that compute the lane's elements of ``operation``."""
        name = operation.name
        element = self.matrix(operation.result)[0]
        operands = {"D": operation.result, **operation.matrices}
        if name in ("load", "store"):
            text, place, operands = self.memory(operation)
            for index in range(2):
                declared, held = place("$row", f"($column + {index}u)")
                pair = (f"$D[{index}]", held)
                target, value = pair if name == "load" else pair[::-1]
                text += f"{{ {declared} {target} = {value}; }}"
            return statements_of(text, operands)
        if name in ("multiply", "multiply_accumulate"):
            return self.shared_product(operation, element, operands)
        text = ""
        if name in ("fill", "diagonal"):
            operands["V"] = operation.arguments[0]
            text = f"{element} $value = {element}($V);"
            values = ["$value", "$value"]
            if name == "diagonal":
                values = [
                    f"($column + {index}u == $row) ? $value : {element}(0)"
                    for index in range(2)
                ]
        elif name == "negate":
            values = [f"-$A[{index}]" for index in range(2)]
        else:
            values = [
                f"{element}($A[{index}] {_ELEMENTWISE[name]} $B[{index}])"
                for index in range(2)
            ]
        for index, value in enumerate(values):
            text += f"$D[{index}] = {value};"
        return statements_of(text, operands)

    def shared_product(self, operation, element, operands):
        """A product: the lane's elements, from the row of ``A`` and the columns of ``B`` that other lanes hold."""
        start = [
            f"float($C[{index}])" if "C" in operands else "0.0" for index in (0, 1)
        ]
        return statements_of(
            f"""
            float $first = {start[0]};
            float $second = {start[1]};
            for (uint $k = 0u; $k < 4u; $k += 1u) {{
                uint $across = ($lane & 22u) | (($k & 2u) << 2u) | ($k & 1u);
                uint $down = ($lane & 9u) | (($k & 2u) << 3u) | (($k & 1u) << 2u);
                float $even = WaveReadLaneAt(float($A[0]), $across);
                float $odd = WaveReadLaneAt(float($A[1]), $across);
                $first += $even * WaveReadLaneAt(float($B[0]), $down);
                $second += $even * WaveReadLaneAt(float($B[1]), $down);
                $first += $odd * WaveReadLaneAt(float($B[0]), $down | 2u);
                $second += $odd * WaveReadLaneAt(float($B[1]), $down | 2u);
            }}
            $D[0] = {element}($first);
            $D[1] = {element}($second);""",
            operands,
        )


def _is_eight_by_eight(program):
    return all(
        literal_int(value.rows) == literal_int(value.cols) == _SIZE
        for value in walk_ast_values(program)
        if isinstance(value, A.CooperativeMatrixType)
    )


def _entries_that_use_matrices(program):
    """The compute entry points that run a function with subgroup matrices."""
    functions = matrix_functions(program)
    reached = {}
    using = set()
    for function in functions:
        reached.setdefault(function.name, set())
        for value in walk_ast_values(function):
            if isinstance(value, A.CooperativeMatrixType):
                using.add(function.name)
            elif isinstance(value, A.FunctionCallNode):
                reached[function.name].add(call_name(value))
    while True:
        callers = {name for name, calls in reached.items() if calls & using} - using
        if not callers:
            break
        using |= callers
    for stage in program_stages(program):
        kind, entry = getattr(stage, "stage", None), getattr(stage, "entry_point", None)
        if (
            entry is not None
            and entry.name in using
            and str(getattr(kind, "value", kind)).lower() == "compute"
        ):
            yield entry


def lower_lane_matrices(program, target) -> None:
    """Write the subgroup matrices whose elements ``program`` reads lane by lane as those elements."""
    if (
        target == "metal"
        or is_native(program)
        or not reads_lanes(program)
        or not matrices_can_be_written(program, target, _MAPPINGS)
        or not _is_eight_by_eight(program)
    ):
        return
    for entry in _entries_that_use_matrices(program):
        attributes = list(entry.attributes or [])
        if not any(
            str(getattr(attribute, "name", "")).lower() in ("wavesize", "hlsl_wavesize")
            for attribute in attributes
        ):
            size = A.LiteralNode(_LANES, A.PrimitiveType("int"))
            entry.attributes = [*attributes, A.AttributeNode("WaveSize", [size])]
    lower_required_wave_sizes(program, target)
    _LaneMatrices(program, target).run()
