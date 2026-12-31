"""Metal calls of fixed-width functions, such as ``addsat`` and ``mulhi``, on 8- and 16-bit integers."""

from __future__ import annotations

from ..semantics.fixed_width_math import FUNCTIONS as FIXED_WIDTH

__all__ = ["metal_fixed_width_call", "metal_fixed_width_types"]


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
        gen.metal_narrow_integer_type(gen.expression_result_type(arg))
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
    """The call at the width of its operands, or None.

    Unlike min and max, a saturating sum, the high part of a product and
    the other fixed-width functions depend on the bits of the input type.
    """
    types = metal_fixed_width_types(gen, name, arguments)
    if not types:
        return None
    native, _result = types
    args = [
        gen.generate_expression_with_expected(argument, native)
        for argument in arguments
    ]
    if name == "rotate":
        # Metal's narrow rotate can read high bits of the register holding
        # its value (m_fixed_width_functions). Repeat the low byte or half
        # to fill a word so rotating it by any count wraps at the right bit.
        unsigned = "uint" + (native[-1] if native[-1].isdigit() else "")
        mask, copies = (
            ("0xffffu", "0x00010001u")
            if "short" in native
            else ("0xffu", "0x01010101u")
        )
        tiled = f"(({unsigned}({args[0]}) & {mask}) * {copies})"
        return f"{native}(metal::rotate({tiled}, {unsigned}({args[1]})))"
    return f"metal::{name}({', '.join(args)})"
