"""WGSL output of a float whose bits are a constant NaN or infinity pattern.

CrossGL rules and imported sources spell NaN and infinity as bit casts of integer constants, such as
HLSL ``asfloat(0x7fc00000u)``. In WGSL, ``bitcast<f32>(2143289344u)`` is a const-expression, and a
const-expression whose value is not a finite ``f32`` is a shader-creation error (WGSL, "Floating Point
Evaluation" and "const-expressions"): Tint rejects it with ``value nan cannot be represented as 'f32'``.
A call of a user-declared function is never a const-expression, so the bit cast moves into a helper
function and the value is made at run time, with the same bits.
"""

from __future__ import annotations

import struct

from ..ast import LiteralNode

HELPER_NAME = "cgl_f32_from_bits"
EXPONENT_MASK = 0x7F800000


def constant_integer_value(codegen, expr):
    """The value of an integer literal or integer constant ``expr``, else ``None``."""
    if isinstance(expr, LiteralNode) and isinstance(expr.value, str):
        text = expr.value.strip().rstrip("uUlL")
        try:
            return int(text, 0)
        except ValueError:
            return None
    try:
        return codegen.resolve_integer_expression(expr)
    except (TypeError, ValueError):
        return None


def is_non_finite_f32_bits(value):
    """Whether the 32-bit pattern ``value`` is a NaN or an infinity."""
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    return (value & 0xFFFFFFFF) & EXPONENT_MASK == EXPONENT_MASK


def wgsl_f32_literal_from_bits(value):
    """The literal of the normal ``f32`` with the bits ``value``, else ``None``.

    naga does not evaluate a ``bitcast`` in the initializer of a module's ``const``.
    """
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    value &= 0xFFFFFFFF
    if value & EXPONENT_MASK in (0, EXPONENT_MASK):
        return None
    mantissa, exponent = (
        struct.unpack("<f", struct.pack("<I", value))[0].hex().split("p")
    )
    literal = f"{mantissa.rstrip('0').rstrip('.')}p{exponent}f"
    return f"({literal})" if literal.startswith("-") else literal


def wgsl_runtime_f32_from_bits(codegen, rendered):
    """``rendered``, a ``u32`` or ``i32`` value, reinterpreted as ``f32`` through the run-time helper."""
    # A module function can also be hidden by a parameter or a local at its call site. Use the
    # emitted names, including escaped identifiers and overload suffixes, in each lexical scope.
    used = set(codegen._function_signature_identifier_names.values())
    used.update(codegen._type_identifier_names.values())
    used.update(codegen._module_identifier_names.values())
    for scope in codegen._identifier_alias_scopes:
        used.update(scope.values())
    name = codegen.unique_wgsl_identifier(HELPER_NAME, used)
    helpers = codegen._half_conversion_helpers
    if name not in helpers:
        helpers[name] = (
            f"fn {name}(bits: u32) -> f32 {{\n    return bitcast<f32>(bits);\n}}"
        )
    return f"{name}(bitcast<u32>({rendered}))"
