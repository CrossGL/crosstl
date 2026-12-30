"""Products of two transposed matrices, which Mesa's Vulkan drivers multiply with the wrong sizes.

HLSL and Slang build a matrix from rows and multiply with ``mul``, so their programs give ``transpose(mat3x4(r0, r1,
r2)) * transpose(world)`` in the languages with columns. Mesa's SPIR-V reader, which all its Vulkan drivers share,
turns such a product into ``transpose(world * mat3x4(r0, r1, r2))``, but keeps the sizes of the first operands. When a
matrix isn't square, the driver crashes while it builds the pipeline. :func:`multiply_before_transposing` writes that
form itself. It adds the same products in the same order, and transposes once instead of twice. DXC and slangc hand
such products of HLSL and Slang to SPIR-V as they stand, so these targets get it too. Their matrices consist of rows:
``mat3x4(c0, c1, c2)`` is the one that they transpose, and ``transpose(mat3x4(c0, c1, c2))`` is not.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .integer_matrices import native_matrix_shape
from .rewrite import call, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker

__all__ = ["multiply_before_transposing"]

_COLUMNS = frozenset(
    {"vulkan", "spirv", "opengl", "glsl", "gles", "essl", "webgl", "wgsl", "webgpu"}
)
_ROWS = frozenset({"directx", "hlsl", "slang"})


def multiply_before_transposing(program, target) -> int:
    """Rewrite ``transpose(a) * transpose(b)`` as ``transpose(b * a)`` where ``a`` or ``b`` isn't known to be square;
    returns how many products changed."""
    if target not in _COLUMNS | _ROWS or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Products(program, target in _ROWS)
    walker.run_program()
    return walker.count


class _Products(ScopedWalker):
    infers_locals = True

    def __init__(self, program, has_rows):
        super().__init__(program)
        self.has_rows = has_rows
        self.count = 0

    def visit_slots(self, node, slots):
        for field, key in slots:
            child = get_child(node, field, key)
            if not isinstance(child, A.BinaryOpNode) or child.op != "*":
                continue
            left, right = self.operand(child.left), self.operand(child.right)
            if left is None or right is None:
                continue
            if self.is_square(left) and self.is_square(right):
                continue
            # The right operand is evaluated first now.
            if is_pure(left) and is_pure(right):
                product = A.BinaryOpNode(right, "*", left)
                set_child(node, field, key, call("transpose", [product]))
                self.count += 1

    def operand(self, node):
        """``m`` where the target's text for ``node`` is ``transpose(m)``, else ``None``."""
        if "transpose" in self.scope.functions:
            return None
        if self.has_rows and _has_columns(node):
            return call("transpose", [node])
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) != "transpose"
            or len(node.arguments) != 1
        ):
            return None
        value = node.arguments[0]
        return None if self.has_rows and _has_columns(value) else value

    def is_square(self, node):
        found = _constructed(node) or self.scope.node_type(node)
        if isinstance(found, A.NamedType):
            found = native_matrix_shape(found.name)
        if isinstance(found, A.MatrixType):
            return found.rows == found.cols
        return found is not None and found.rows == found.columns


def _has_columns(node):
    """Whether ``node`` makes a matrix of the vectors of its columns."""
    shape = _constructed(node)
    columns = getattr(shape, "cols", None) or getattr(shape, "columns", None)
    return columns is not None and len(node.arguments) == columns


def _constructed(node):
    """The type or the shape of the matrix that ``node`` constructs, else ``None``."""
    if isinstance(node, A.ConstructorNode):
        return node.constructor_type
    if isinstance(node, A.FunctionCallNode):
        return native_matrix_shape(call_name(node))
    return None
