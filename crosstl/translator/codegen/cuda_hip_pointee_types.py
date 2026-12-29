"""The type of the value that ``*p`` reads in CUDA and HIP output.

Both generators choose between ``max`` and ``fmaxf``, and between an operator and a vector helper, by the type of an
operand. ``*p`` has the type that ``p`` points to, and not that of ``p``.
"""

from ..ast import BinaryOpNode, UnaryOpNode

__all__ = ["dereferenced_type"]


def dereferenced_type(codegen, pointer):
    """The type of ``*pointer``, or ``None`` when it isn't known."""
    if isinstance(pointer, UnaryOpNode) and pointer.op == "&":
        return codegen.expression_result_type(pointer.operand)
    if isinstance(pointer, BinaryOpNode) and pointer.op in ("+", "-"):
        return dereferenced_type(codegen, pointer.left) or dereferenced_type(
            codegen, pointer.right
        )
    declared = codegen.expression_result_type(pointer)
    if declared is None or codegen.vector_type_info(declared) is not None:
        return None
    return codegen.pointee_type(declared)
