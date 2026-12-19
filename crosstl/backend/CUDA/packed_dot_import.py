"""CrossGL form of the CUDA and HIP ``__dp4a`` packed integer dot product.

``__dp4a(a, b, c)`` (CUDA Math API, "Integer Intrinsics"; HIP declares the same
overloads) adds the dot product of the four 8-bit lanes packed in ``a`` and ``b`` to
the accumulator ``c``. The signed overload reads the lanes as signed bytes, the
unsigned overload as unsigned bytes, and the accumulator and result have the
overload's signedness. CrossGL spells the same operation with HLSL's
``dot4add_i8packed`` and ``dot4add_u8packed``, whose packed operands are ``uint`` bit
patterns and whose accumulator is ``int`` or ``uint`` respectively; the Metal, GLSL,
WGSL, HLSL and Slang generators lower those names, and the CUDA and HIP generators
write ``__dp4a`` back.

The CUDA importer used to write ``dot4I8Packed(a, b) + c``, a name no generator
declares, so every target refused the kernel, and the HIP importer kept ``__dp4a``
verbatim, which only CUDA and HIP declare.
"""

from __future__ import annotations

import re

__all__ = ["format_packed_dot_call"]

_UNSIGNED_WORDS = {"unsigned", "uint", "u32", "uint32_t", "size_t"}
_SIGNED_WORDS = {"int", "i32", "int32_t", "signed"}


def _type_signedness(type_text):
    """``"unsigned"``, ``"signed"`` or ``None`` for a declared type spelling."""
    if not type_text:
        return None
    words = set(re.findall(r"[A-Za-z_]\w*", str(type_text)))
    if words & _UNSIGNED_WORDS:
        return "unsigned"
    if words & _SIGNED_WORDS:
        return "signed"
    return None


def _element_signedness(type_text):
    """The signedness of the element of a pointer or array type spelling."""
    if not type_text:
        return None
    text = str(type_text).strip()
    match = re.fullmatch(
        r"(?:array|ptr|StructuredBuffer|RWStructuredBuffer)<\s*(.+?)\s*(?:,.*)?>", text
    )
    if match is not None:
        return _type_signedness(match.group(1))
    return _type_signedness(text)


def _operand_signedness(converter, node):
    """The signedness of ``node`` when the importer can tell it, else ``None``."""
    if isinstance(node, str):
        # A literal argument arrives as its source text, suffix included.
        if re.fullmatch(r"0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*", node.strip()):
            return "unsigned" if "u" in node.lower() else "signed"
        return _type_signedness(converter.lookup_variable_type(node))
    kind = type(node).__name__
    if kind == "LiteralNode":
        text = str(getattr(node, "value", "")).strip()
        if re.fullmatch(r"0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*", text):
            return "unsigned" if "u" in text.lower().rstrip("l")[-1:] else "signed"
        return None
    if kind == "ArrayAccessNode":
        array = getattr(node, "array", None)
        if isinstance(array, str):
            return _element_signedness(converter.lookup_variable_type(array))
        return _operand_signedness(converter, array)
    if kind == "CastNode":
        return _type_signedness(getattr(node, "target_type", None))
    if kind == "UnaryOpNode":
        if getattr(node, "op", None) == "-":
            return "signed"
        return _operand_signedness(converter, getattr(node, "operand", None))
    if kind == "BinaryOpNode":
        signs = {
            _operand_signedness(converter, getattr(node, side, None))
            for side in ("left", "right")
        }
        if "unsigned" in signs:
            return "unsigned"
        if "signed" in signs:
            return "signed"
    if kind == "MemberAccessNode":
        object_name = getattr(node, "object", None)
        if isinstance(object_name, str):
            return _type_signedness(converter.lookup_variable_type(object_name))
    return None


def format_packed_dot_call(converter, name, nodes, args):
    """The CrossGL text of a ``__dp4a`` call, or ``None`` when ``name`` is not one.

    ``nodes`` are the parsed arguments and ``args`` their CrossGL text. The
    accumulator's signedness selects the overload, as it does in C++ overload
    resolution for a call whose operands agree; a call no declaration types (three
    integer literals) is the signed overload, since an unsuffixed literal is ``int``.
    """
    if not isinstance(name, str):
        return None
    bare = name[2:] if name.startswith("::") else name
    if bare != "__dp4a" or len(args) != 3 or len(nodes) != 3:
        return None

    signs = [_operand_signedness(converter, node) for node in nodes]
    unsigned = signs[2] == "unsigned" or (
        signs[2] is None and "unsigned" in signs[:2] and "signed" not in signs[:2]
    )
    if unsigned:
        operands = [
            arg if sign == "unsigned" else f"uint({arg})"
            for arg, sign in zip(args[:2], signs[:2])
        ]
        return f"dot4add_u8packed({operands[0]}, {operands[1]}, {args[2]})"
    return f"dot4add_i8packed(uint({args[0]}), uint({args[1]}), {args[2]})"
