"""Componentwise functions of whole matrices, such as ``abs(m)`` and ``max(m, 0.0)``.

HLSL takes a matrix wherever a function works component by component (HLSL intrinsic reference). GLSL, Metal, WGSL,
SPIR-V and the other targets have these functions for scalars and vectors only. Here such a call goes through a
helper function that computes one column after the other, which evaluates every argument once. A scalar beside the
matrices fills a column. Slang has these functions for matrices alone, and slangc writes invalid SPIR-V for them.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .integer_matrices import MatrixWalker, declare_matrix_helpers
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["MATRIX_FUNCTIONS", "compute_matrices_by_column"]

_KEEPING_TARGETS = frozenset({"", "cgl", "crossgl", "directx", "hlsl"})
MATRIX_FUNCTIONS = frozenset(
    "abs acos asin atan atan2 ceil clamp cos cosh dFdx dFdxCoarse dFdxFine dFdy dFdyCoarse dFdyFine degrees exp exp2"
    " floor fmod fract fwidth fwidthCoarse fwidthFine inverseSqrt inversesqrt log log10 log2 max min mix mod pow"
    " radians round roundEven sign sin sinh smoothstep sqrt step tan tanh trunc".split()
)
_TESTS = frozenset({"isfinite", "isinf", "isnan"})


class _Functions(MatrixWalker):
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
        if not isinstance(node, A.FunctionCallNode):
            return node
        name = call_name(node)
        if name not in MATRIX_FUNCTIONS | _TESTS or name in self.scope.functions:
            return node
        arguments = list(node.arguments or [])
        matrices = [self.matrix(argument) for argument in arguments]
        known = [shape for shape in matrices if shape is not None]
        if not known or not all(
            shape.is_native and shape.same_size(known[0]) for shape in known
        ):
            return node
        shapes = [
            shape or self.value(argument)
            for shape, argument in zip(matrices, arguments)
        ]
        if any(
            shape is None or shape.rows > 1 for shape in shapes if shape not in known
        ):
            return node
        columns = [
            f"{name}({', '.join(self.column(shape, 'abc'[at], index, known[0]) for at, shape in enumerate(shapes))})"
            for index in range(known[0].columns)
        ]
        result = known[0].with_kind("b") if name in _TESTS else known[0]
        return self.helper(name, result, shapes, columns, arguments)


def compute_matrices_by_column(program, target) -> int:
    """Write componentwise functions of matrices as helper functions; returns their number."""
    target = str(target or "").lower()
    if target in _KEEPING_TARGETS:
        return 0
    walker = _Functions(program, target)
    walker.run_program()
    return declare_matrix_helpers(program, walker)
