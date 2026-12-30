"""The type operand of a CUDA or HIP ``sizeof``, spelled as the CrossGL type it imports as.

``sizeof(long long)``, ``sizeof(size_t)`` or ``sizeof(__nv_bfloat16)`` used to reach CrossGL with the source
spelling. CrossGL cannot parse a multi-word C type there, and it has no ``size_t`` or ``__nv_bfloat16``, so the
operand is converted like any declared type. The value is then folded per target, and a type whose layout is the
target's (a three-component vector, a structure) is refused there rather than here.
"""

from __future__ import annotations

import re

from ...translator.semantics.sizeof_values import (
    SizeofUnsupportedError,
    sizeof_type_bytes,
)
from ..assignment_operands import grouped_operand
from ..common_ast import BinaryOpNode, FunctionCallNode

__all__ = ["operator_operand", "sizeof_type_operand", "surface_arguments"]

# Built-in arithmetic type spellings of CUDA C++ and HIP: C keywords, <cstdint> names and the vector types.
_BUILTIN_TYPE = re.compile(
    r"(?:(?:unsigned|signed|long|short|int|char|float|double|bool)\b\s*)+"
    r"|size_t|ptrdiff_t|(?:__)?(?:half|hip_bfloat16)2?|__nv_bfloat162?"
    r"|u?int(?:8|16|32|64)_t"
    r"|(?:u?char|u?short|u?int|u?long|u?longlong|float|double|half)[1-4]"
)


def sizeof_type_operand(operand, convert_type):
    """Return the CrossGL spelling of a built-in ``sizeof`` type operand, or ``None`` to keep the operand.

    A spelling CrossGL already sizes, such as ``float`` or ``float4``, is kept as written.
    """
    text = " ".join(str(operand).split())
    if not _BUILTIN_TYPE.fullmatch(text):
        return None
    try:
        sizeof_type_bytes(text)
        return None
    except SizeofUnsupportedError:
        pass
    converted = convert_type(text)
    return converted if converted and converted != text else None


def operator_operand(visitor, node):
    """Keep the type of a byte count used as an operand, including through a saved CrossGL file.

    CUDA and HIP give sizeof the unsigned 64-bit type size_t. A plain folded byte count
    suffices for an ordinary assignment, but in an expression it can change the type of
    the other operand, the result and every following operation.
    """
    text = grouped_operand(visitor, node)
    if (
        visitor.in_device_code
        and isinstance(node, FunctionCallNode)
        and node.name == "sizeof"
    ):
        return f"u64({text})"
    return text


def surface_arguments(visitor, call, arguments):
    """Render surface arguments, keeping a byte stride in its source spelling.

    The surface reader divides the byte offset by the element size on the
    source tree. The printed product survives only in an unconverted call.
    The value being stored still needs the usual arithmetic conversions.
    """
    operands = visitor.surface_call_operands(call)
    offset = None
    if operands is not None:
        position = 1 if operands[2] is None else 2
        if position < len(arguments):
            offset = arguments[position]
    if not isinstance(offset, BinaryOpNode) or offset.op != "*":
        return [visitor.visit(arg) for arg in arguments]
    return [
        (
            f"({grouped_operand(visitor, arg.left)} * {grouped_operand(visitor, arg.right)})"
            if arg is offset
            else visitor.visit(arg)
        )
        for arg in arguments
    ]
