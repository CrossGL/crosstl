"""The functions of Mojo's ``std.bit`` in CrossGL.

``std.bit`` (Mojo 1.2, ``stdlib/std/bit/bit.mojo``) defines each on an integer scalar or vector and returns a value of
the operand's type. CrossGL has GLSL's ``bitCount``, ``bitfieldReverse``, ``findLSB`` and ``findMSB`` on 32-bit
integers (GLSL 4.60 section 8.8), which give the others:

- ``count_leading_zeros(x)`` is ``31 - findMSB(uint(x))``, 32 for zero, since ``findMSB(0u)`` is -1;
- ``count_trailing_zeros(x)`` counts the bits below the lowest set one, ``bitCount(~x & (x - 1))`` of the
  unsigned ``x``, 32 for zero;
- ``bit_width(x)`` is ``findMSB(x) + 1``: Mojo complements a negative ``x`` first, and ``findMSB`` of a negative
  value is the index of its highest clear bit;
- ``log2_floor(x)`` is ``findMSB(max(x, 0))``, -1 for zero and for a negative value;
- ``log2_ceil(x)`` is 0 up to 1 and ``log2_floor(x - 1) + 1`` above;
- ``next_power_of_two(x)`` is 1 up to 1 and ``1 << bit_width(x - 1)`` above;
- ``prev_power_of_two(x)`` is 0 up to 0 and ``1 << (bit_width(x) - 1)`` above.

An operand of another width has no such CrossGL function and is refused, except ``bit_not``, which every width has.
"""

from __future__ import annotations

from .mojo_value_types import scalar_and_width, vector_type

__all__ = ["BIT_RULES"]


def _operand(converter, call):
    """``(text, scalar, width)`` of the call's 32-bit integer operand, or a reason it has none."""
    node = call.argument(0, "val") or call.argument(0, "x")
    shape = scalar_and_width(converter.expression_type(node))
    if shape is None:
        return "the type of its operand is not known"
    if shape[0] not in {"int", "uint"}:
        return f"its operand is {shape[0]}, and CrossGL's bit functions take 32-bit integers"
    return (converter.generate_expression(node), *shape)


def _convert(scalar, width, text):
    return f"{vector_type(scalar, width)}({text})"


def _bit_rule(write, once=True):
    """A rule for ``write(text, scalar, width)``; ``once`` says that ``write`` reads its operand one time."""

    def rule(converter, call):
        operand = _operand(converter, call)
        if isinstance(operand, str):
            return converter.refuse_library_call(call, operand)
        if not once and not converter.repeatable(call.arguments[0]):
            return converter.refuse_library_call(
                call,
                "its CrossGL form reads the operand twice, and the operand calls a function",
            )
        text, scalar, width = operand
        return write(text, scalar, width), vector_type(scalar, width)

    return rule


def _splat(value, scalar, width):
    literal = f"{value}u" if scalar == "uint" else f"{value}"
    return literal if width == 1 else f"{vector_type(scalar, width)}({literal})"


def _count_leading_zeros(text, scalar, width):
    highest = f"findMSB({_convert('uint', width, text) if scalar == 'int' else text})"
    count = f"({_splat(31, 'int', width)} - {highest})"
    return count if scalar == "int" else _convert("uint", width, count)


def _count_trailing_zeros(text, scalar, width):
    word = _convert("uint", width, text) if scalar == "int" else text
    count = f"bitCount(~{word} & ({word} - {_splat(1, 'uint', width)}))"
    return count if scalar == "int" else _convert("uint", width, count)


def _byte_swap(text, scalar, width):
    word = _convert("uint", width, text) if scalar == "int" else text

    def shifted(operator, count):
        return f"({word} {operator} {_splat(count, 'uint', width)})"

    swapped = (
        f"({shifted('>>', 24)} | ({shifted('>>', 8)} & {_splat('0xff00', 'uint', width)}) | "
        f"({shifted('<<', 8)} & {_splat('0xff0000', 'uint', width)}) | {shifted('<<', 24)})"
    )
    return _convert("int", width, swapped) if scalar == "int" else swapped


def _highest_bit(text, scalar, width):
    highest = f"findMSB({text})"
    return highest if scalar == "int" else _convert("uint", width, highest)


def _bit_width(text, scalar, width):
    return f"({_highest_bit(text, scalar, width)} + {_splat(1, scalar, width)})"


def _log2_floor(text, scalar, width):
    if scalar == "int":
        text = f"max({text}, {_splat(0, scalar, width)})"
    return _highest_bit(text, scalar, width)


def _above_one(text, scalar, width):
    """``bit_width(max(x, 1) - 1)``: 0 up to 1."""
    one = _splat(1, scalar, width)
    return _bit_width(f"(max({text}, {one}) - {one})", scalar, width)


def _next_power_of_two(text, scalar, width):
    return f"({_splat(1, scalar, width)} << {_above_one(text, scalar, width)})"


def _prev_power_of_two(converter, call):
    operand = _operand(converter, call)
    if isinstance(operand, str):
        return converter.refuse_library_call(call, operand)
    text, scalar, width = operand
    if width != 1 or not converter.repeatable(call.arguments[0]):
        return converter.refuse_library_call(
            call,
            "its CrossGL form selects by a scalar condition and reads the operand twice",
        )
    zero = _splat(0, scalar, 1)
    return (
        f"(({text} > {zero}) ? ({_splat(1, scalar, 1)} << {_highest_bit(text, scalar, 1)}) : {zero})",
        scalar,
    )


def _bit_not(converter, call):
    node = call.argument(0, "val")
    shape = scalar_and_width(converter.expression_type(node))
    if shape is None or shape[0] in {"bool", "half", "float", "double"}:
        return converter.refuse_library_call(call, "its operand is not an integer")
    return f"(~{converter.generate_expression(node)})", vector_type(*shape)


def _rotate(left):
    def rule(converter, call):
        operand = _operand(converter, call)
        if isinstance(operand, str):
            return converter.refuse_library_call(call, operand)
        text, scalar, width = operand
        shift = converter.compile_time_integer(call.parameter(0, "shift"))
        if shift is None:
            return converter.refuse_library_call(call, "its shift is not a literal")
        # Mojo rotates the other way by a negative shift, and LLVM's fshl takes the shift modulo the width.
        shift = (shift if left else -shift) % 32
        if shift == 0:
            return text, vector_type(scalar, width)
        if not converter.repeatable(call.arguments[0]):
            return converter.refuse_library_call(
                call,
                "its CrossGL form reads the operand twice, and the operand calls a function",
            )
        word = _convert("uint", width, text) if scalar == "int" else text
        rotated = (
            f"(({word} << {_splat(shift, 'uint', width)}) | "
            f"({word} >> {_splat(32 - shift, 'uint', width)}))"
        )
        if scalar == "int":
            rotated = _convert("int", width, rotated)
        return rotated, vector_type(scalar, width)

    return rule


BIT_RULES = {
    "bit_not": _bit_not,
    "bit_reverse": _bit_rule(lambda text, scalar, width: f"bitfieldReverse({text})"),
    "bit_width": _bit_rule(_bit_width),
    "byte_swap": _bit_rule(_byte_swap, once=False),
    "count_leading_zeros": _bit_rule(_count_leading_zeros),
    "count_trailing_zeros": _bit_rule(_count_trailing_zeros, once=False),
    "log2_ceil": _bit_rule(_above_one),
    "log2_floor": _bit_rule(_log2_floor),
    "next_power_of_two": _bit_rule(_next_power_of_two),
    "pop_count": _bit_rule(
        lambda text, scalar, width: (
            f"bitCount({text})"
            if scalar == "int"
            else _convert("uint", width, f"bitCount({text})")
        )
    ),
    "prev_power_of_two": _prev_power_of_two,
    "rotate_bits_left": _rotate(True),
    "rotate_bits_right": _rotate(False),
}
