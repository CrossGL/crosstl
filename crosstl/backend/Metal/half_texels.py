"""Texels of Metal's ``half`` textures as operands of arithmetic.

``texture2d<half>::sample``, ``read`` and ``gather`` return ``half4`` (MSL specification, section 6.12), while
CrossGL's texture functions return 32-bit components. A declaration such as ``half4 c = t.read(p);`` converts the
value, but in ``t.read(p) * h`` the operands of the multiplication would differ: a target with 16-bit arithmetic
refuses to mix the two vector types, and the others would compute with a value that was never rounded to ``half``.
The importer therefore writes the conversion that the return type implies.
"""

from __future__ import annotations

from ..common_ast import (
    MemberAccessNode,
    MethodCallNode,
    TextureSampleNode,
    UnaryOpNode,
)

__all__ = ["render_half_texel_operand"]

_TEXEL_METHODS = frozenset(
    {"sample", "read", "gather", "sample_compare", "gather_compare"}
)
_OPERATORS = frozenset({"+", "-", "*", "/"})


def _reads_texel(codegen, expression):
    while isinstance(expression, (MemberAccessNode, UnaryOpNode)):
        expression = (
            expression.object
            if isinstance(expression, MemberAccessNode)
            else expression.operand
        )
    if isinstance(expression, TextureSampleNode):
        return True
    return (
        isinstance(expression, MethodCallNode)
        and str(expression.method) in _TEXEL_METHODS
        and codegen.metal_texture_method_result_type(
            expression.object, expression.method
        )
        is not None
    )


def render_half_texel_operand(codegen, operator, operand, rendered, source_type):
    """``rendered`` converted to the ``half`` type that ``operand``, a texel or part of one, has in Metal."""
    if operator not in _OPERATORS or source_type is None:
        return rendered
    vector = codegen.metal_small_vector_type_parts(source_type)
    element = vector[0] if vector is not None else source_type
    if codegen.normalized_metal_type(
        codegen.resolve_type_alias(element)
    ) != "half" or not _reads_texel(codegen, operand):
        return rendered
    return f"{codegen.map_type(source_type)}({rendered})"
