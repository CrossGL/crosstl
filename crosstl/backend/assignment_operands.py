"""Operands of C-family importers that must stay grouped in CrossGL output.

An importer writes an assignment without parentheses, because as a statement it
needs none. As the operand of another operator it does: ``(t -= 3) > 0`` written
as ``t -= 3 > 0`` reads back as ``t -= (3 > 0)``, since assignment binds more
loosely than every other operator except the comma.
"""

from .common_ast import AssignmentNode, FunctionCallNode


def grouped_operand(visitor, node, *, surface_offset=False):
    """Render ``node`` as an operand, keeping an assignment as one group.

    For CUDA and HIP device arithmetic, sizeof has unsigned 64-bit type.
    Preserve it even for a folded byte count, since its type can change the
    other operand and the result of every following operation. Surface
    byte offsets keep their original factors for element indexing.
    """
    text = visitor.visit(node)
    if isinstance(node, AssignmentNode) and text is not None:
        return f"({text})"
    if (
        isinstance(node, FunctionCallNode)
        and node.name == "sizeof"
        and getattr(visitor, "in_device_code", False)
        and not surface_offset
    ):
        return f"u64({text})"
    return text
