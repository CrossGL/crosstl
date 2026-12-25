"""Whether a program passes a buffer of bytes to a helper that takes a pointer to them, which HLSL output refuses.

The HLSL generator holds each element of ``ids: array<u8>`` in 32 bits and gives a helper's ``ptr<u8>`` parameter the
bytes of a word, and refuses the call where the two meet. :mod:`.memory_pointers` writes such pointers on the words of
the buffer when the generator has refused them (:mod:`.word_view_fallback`), after the whole program was generated.
:func:`passes_byte_buffers` finds the call before that, so a large program is translated once.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from .hub_types import call_name, type_from_node
from .memory_places import pointee_type

__all__ = ["passes_byte_buffers"]


def _is_byte(declared) -> bool:
    scalar = type_from_node(declared) if declared is not None else None
    return (
        scalar is not None
        and scalar.lanes == 1
        and scalar.kind in "iu"
        and scalar.bits == 8
    )


def passes_byte_buffers(program) -> bool:
    """Whether an entry point of ``program`` passes an ``array<u8>`` parameter for a ``ptr<u8>`` one."""
    functions = list(program_function_nodes(program))
    takes = {}
    for function in functions:
        for index, parameter in enumerate(function.parameters or []):
            if _is_byte(pointee_type(parameter, "param_type")):
                takes.setdefault(function.name, set()).add(index)
    if not takes:
        return False
    for function in functions:
        buffers = {
            parameter.name
            for parameter in function.parameters or []
            if isinstance(parameter.param_type, A.ArrayType)
            and parameter.param_type.size is None
            and _is_byte(parameter.param_type.element_type)
            and any(
                attribute.name in ("binding", "group")
                for attribute in getattr(parameter, "attributes", None) or ()
            )
        }
        if not buffers:
            continue
        for node in function_body_nodes(function):
            if not isinstance(node, A.FunctionCallNode):
                continue
            arguments = node.arguments or []
            for index in takes.get(call_name(node), ()):
                if (
                    index < len(arguments)
                    and isinstance(arguments[index], A.IdentifierNode)
                    and arguments[index].name in buffers
                ):
                    return True
    return False
