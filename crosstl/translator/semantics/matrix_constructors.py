"""``mat3(v, i, 1, w)``: matrices built from integers, booleans or vectors that do not fill whole columns.

CrossGL follows GLSL, whose matrix constructors convert every argument and take the components of scalars and vectors
in order (GLSL 4.60 section 5.4.2); HLSL does the same. WGSL and Metal take only floating-point scalars or whole
columns, Slang refuses a mixture of vector types, and the helper types of CUDA and HIP and Mojo's structures convert
no vector. Here each column becomes one vector constructor, ``mat3(vec3(v, i), vec3(1, w), ...)``. Where a vector
spans two columns, a helper function builds the matrix from the components.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .integer_matrices import (
    MatrixWalker,
    declare_matrix_helpers,
    native_matrix_shape,
    whole_columns,
)
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["build_matrices_by_column"]

_TARGETS = frozenset({"wgsl", "webgpu", "slang", "metal", "cuda", "hip", "mojo"})
# Metal's generator writes such constructors as helper functions itself.
_SPANNING_TARGETS = _TARGETS - {"metal"}


class _Constructors(MatrixWalker):
    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            self._walk(child)
            made = self.by_column(child)
            if made is not child:
                set_child(node, field, key, made)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def by_column(self, node):
        if isinstance(node, A.FunctionCallNode):
            shape = native_matrix_shape(call_name(node))
        elif isinstance(node, A.ConstructorNode) and not node.named_arguments:
            shape = native_matrix_shape(getattr(node.constructor_type, "name", None))
        else:
            return node
        arguments = list(node.arguments or [])
        if shape is None or not arguments:
            return node
        # A four-component vector can supply both columns of a 2x2 matrix.
        # The other targets already accept it or build the columns themselves.
        if len(arguments) == 1 and (
            self.target not in {"wgsl", "webgpu", "cuda", "hip"}
            or shape.columns != 2
            or shape.rows != 2
        ):
            return node
        if any(self.matrix(argument) is not None for argument in arguments):
            return node
        shapes = [self.value(argument) for argument in arguments]
        if None in shapes or (
            sum(held.rows for held in shapes) != shape.rows * shape.columns
        ):
            return node
        converted = any(
            held.kind != shape.kind and not _is_number(argument)
            for argument, held in zip(arguments, shapes)
        )
        uniform = {held.rows for held in shapes} in ({1}, {shape.rows})
        if uniform and not converted:
            return node
        columns = whole_columns(shape, arguments, shapes)
        if columns is not None:
            node.arguments[:] = columns
        elif self.target in _SPANNING_TARGETS:
            return self.from_elements(shape, arguments, shapes)
        return node


def _is_number(node):
    """Whether ``node`` is a number that takes the type its place asks for."""
    return (
        isinstance(node, A.LiteralNode)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def build_matrices_by_column(program, target) -> int:
    """Give matrix constructors whole columns; returns the number of helper functions written."""
    target = str(target or "").lower()
    if target not in _TARGETS:
        return 0
    walker = _Constructors(program, target)
    walker.run_program()
    return declare_matrix_helpers(program, walker)
