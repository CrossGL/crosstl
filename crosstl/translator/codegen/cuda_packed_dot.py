"""HLSL packed dot products in CUDA and HIP output, as the native ``__dp4a``.

``dot4add_i8packed(a, b, acc)`` and ``dot4add_u8packed(a, b, acc)`` add the dot
product of the four 8-bit lanes packed in the ``uint`` operands ``a`` and ``b`` to
``acc``, reading the lanes as signed or unsigned bytes. CUDA and HIP declare the same
operation as ``__dp4a`` (CUDA Math API, "Integer Intrinsics"), whose signed overload
takes the packed operands as ``int`` bit patterns and whose unsigned overload takes
them as ``unsigned int``. Neither generator lowered the HLSL names, so a program
using them -- including every CUDA or HIP kernel whose ``__dp4a`` the importer now
writes in the HLSL form -- was refused as a foreign built-in call.
"""

from __future__ import annotations

__all__ = ["packed_dot_call"]

_PACKED_DOT_CASTS = {
    "dot4add_i8packed": "int",
    "dot4add_u8packed": "unsigned int",
}


def packed_dot_call(func_name, args, refusal_type, target_label):
    """The ``__dp4a`` text of a packed dot call, or ``None`` for any other call."""
    cast = _PACKED_DOT_CASTS.get(func_name)
    if cast is None:
        return None
    if len(args) != 3:
        raise refusal_type(
            [
                f"function: {func_name} requires 3 arguments in {target_label} "
                f"output; got {len(args)}"
            ]
        )
    left, right, accumulator = args
    return f"__dp4a({cast}({left}), {cast}({right}), {cast}({accumulator}))"
