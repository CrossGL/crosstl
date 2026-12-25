"""``buffer_load`` and ``buffer_store`` of a pointer, for CUDA and HIP.

The Metal reader writes an element access of a ``device T*`` parameter of a helper function with the buffer
functions. A pointer needs none of the access checks of a structured buffer, so these are plain subscripts.
"""

from __future__ import annotations

from ..ast import ArrayAccessNode, AssignmentNode

__all__ = ["pointer_buffer_call"]


def pointer_buffer_call(codegen, name, arguments):
    """The text of the call of ``name``, or ``None`` when it is no buffer access through a pointer."""
    if (name, len(arguments)) not in {("buffer_load", 2), ("buffer_store", 3)}:
        return None
    buffer_type = codegen.expression_result_type(arguments[0])
    if not codegen.type_name_string(buffer_type or "").rstrip().endswith("*"):
        return None
    element = ArrayAccessNode(arguments[0], arguments[1])
    if name == "buffer_load":
        return codegen.visit(element)
    return codegen.format_assignment_expression(AssignmentNode(element, arguments[2]))
