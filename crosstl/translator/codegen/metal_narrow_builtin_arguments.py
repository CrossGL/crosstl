"""Metal builtin arguments of 8- and 16-bit integers.

The Metal generator keeps an 8- or 16-bit integer scalar register in a 32-bit ``int`` or ``uint`` and reduces each
value written to it (``uint(uchar(e))``), while an element of a narrow buffer or array keeps its own type
(``device uchar*``). Metal overloads ``min``, ``max`` and ``clamp`` for each integer width but applies no usual
arithmetic conversions to their arguments, so ``min(ids[i], uint(uchar(n)))`` mixed ``uchar`` and
``uint`` and matched no overload. Under CrossGL's rules a narrow scalar operand is promoted to ``int`` (C++
[conv.prom]), so the call computes on the 32-bit register type; each narrow scalar argument is converted to it
explicitly.
"""

from __future__ import annotations

from ..semantics.fixed_width_math import FUNCTIONS as FIXED_WIDTH

__all__ = [
    "NARROW_REGISTER_UNIFIED_BUILTINS",
    "narrow_scalar_register_type",
    "metal_fixed_width_call",
    "metal_fixed_width_types",
]

# Builtins whose integer overloads take every argument at one type.
NARROW_REGISTER_UNIFIED_BUILTINS = frozenset({"clamp", "max", "min"})

# CrossGL spellings of the 8- and 16-bit integer scalars -> the Metal register type that holds them.
_NARROW_SCALAR_REGISTERS = {
    "i8": "int",
    "int8": "int",
    "int8_t": "int",
    "char": "int",
    "signed char": "int",
    "i16": "int",
    "int16": "int",
    "int16_t": "int",
    "short": "int",
    "u8": "uint",
    "uint8": "uint",
    "uint8_t": "uint",
    "uchar": "uint",
    "unsigned char": "uint",
    "u16": "uint",
    "uint16": "uint",
    "uint16_t": "uint",
    "ushort": "uint",
    "unsigned short": "uint",
}


def narrow_scalar_register_type(type_name):
    """The 32-bit register type of an 8- or 16-bit integer scalar type spelling, else ``None``."""
    if not isinstance(type_name, str):
        return None
    return _NARROW_SCALAR_REGISTERS.get(" ".join(type_name.split()))


def metal_fixed_width_types(gen, name, arguments):
    """Native narrow operand and result types for a fixed-width call, or None."""
    if (
        not isinstance(name, str)
        or name not in FIXED_WIDTH
        or name in {"mad24", "mul24"}
        or name in gen.user_function_names
        or len(arguments) != FIXED_WIDTH[name]
    ):
        return None
    types = [
        gen.metal_native_narrow_bitcast_storage_type(gen.expression_result_type(arg))
        for arg in arguments
    ]
    native = types[0]
    if not native or any(value != native for value in types[1:]):
        return None
    # absdiff of two signed operands returns the unsigned magnitude.
    result = (
        "u" + native if name == "absdiff" and not native.startswith("u") else native
    )
    return native, result


def metal_fixed_width_call(gen, name, arguments):
    """Keep the source overload when Metal holds a narrow local in 32 bits.

    Unlike min and max, a saturating sum, the high part of a product and
    the other fixed-width functions depend on the bits of the input type.
    Widen the result again so it can participate in the surrounding register
    expression, particularly when the operands are vectors.
    """
    types = metal_fixed_width_types(gen, name, arguments)
    if not types:
        return None
    native, result = types
    width = native[-1] if native[-1].isdigit() else ""
    unsigned = "uint" + width
    carrier = unsigned if result.startswith("u") else "int" + width
    args = [gen.generate_expression(arg) for arg in arguments]
    if name == "rotate":
        # Metal's narrow rotate can read high bits of the register holding
        # its value (m_fixed_width_functions). Repeat the low byte or half
        # to fill a word so rotating it by any count wraps at the right bit.
        mask, copies = (
            ("0xffffu", "0x00010001u")
            if "short" in native
            else ("0xffu", "0x01010101u")
        )
        tiled = f"(({unsigned}({args[0]}) & {mask}) * {copies})"
        rotated = f"metal::rotate({tiled}, {unsigned}({args[1]}))"
        return f"{carrier}({native}({rotated}))"
    params = ", ".join(f"{native}({arg})" for arg in args)
    return f"{carrier}(metal::{name}({params}))"
