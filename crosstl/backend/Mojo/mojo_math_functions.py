"""The functions of Mojo's ``std.math`` whose CrossGL form depends on their operands' type.

``std.math`` (Mojo 1.2, ``stdlib/std/math/math.mojo``) defines them on scalars and vectors:

- ``//``, ``%``, ``divmod``, ``align_down`` and ``align_up`` round the quotient towards negative infinity, whereas a
  CrossGL integer division truncates it (GLSL 4.60 section 5.9). For signed operands the quotient is corrected by one
  when the remainder is not zero and its sign differs from the divisor's. ``ceildiv`` rounds up.
- ``isclose(a, b, atol, rtol)`` is ``a == b`` or, for finite operands, ``|a - b| <= max(atol, rtol * max(|a|, |b|))``;
  ``symmetrical=False`` uses ``atol + rtol * |b|``, and ``equal_nan=True`` makes two NaNs close.
- ``ulp(x)`` is the distance from ``|x|`` to the next value of the type, and to the previous one for the largest.
- ``frexp(x)`` is the mantissa and the exponent of ``x``, both of its type, which two functions of the output
  return. ``modf(x)`` is ``trunc(x)`` and the rest.
- ``mulwide(a, b)`` is the 64-bit product of two 32-bit integers.
- ``recip(x)`` is ``1 / x``, of which the GPU instructions MAX uses are approximations.

``gamma(x)`` is C's ``tgamma``. ``scalb`` takes a floating-point exponent. A fractional exponent produces a NaN,
and either infinity has special rules for zero and infinite bases.
"""

from __future__ import annotations

import re

from .mojo_value_types import (
    FLOAT_SCALARS,
    SIGNED_SCALARS,
    UNSIGNED_SCALARS,
    scalar_and_width,
    vector_type,
)

__all__ = ["MATH_RULES", "floor_quotient", "floor_remainder"]

_TWICE = (
    "its CrossGL form reads an operand more than once, and the operand calls a function"
)


def _corrected_lanes(text, divisor, scalar):
    """-1 in each lane whose remainder is not zero and has the sign the divisor has not, else 0."""
    signed = f"({text} % {divisor})"
    if re.fullmatch(r"\w+\(\d+\)", divisor) is None:
        signed = f"({signed} * sign({divisor}))"
    return f"({signed} >> {SIGNED_SCALARS[scalar] - 1})"


def floor_quotient(text, divisor, scalar, width):
    """``text // divisor`` of two scalars or vectors."""
    if scalar in UNSIGNED_SCALARS:
        return f"({text} / {divisor})"
    if scalar in FLOAT_SCALARS:
        return f"floor({text} / {divisor})"
    if width != 1:
        return f"(({text} / {divisor}) + {_corrected_lanes(text, divisor, scalar)})"
    if divisor.isdigit():
        return f"(({text} / {divisor}) - ((({text} % {divisor}) < 0) ? 1 : 0))"
    return (
        f"(({text} / {divisor}) - (((({text} % {divisor}) != 0) && "
        f"(({text} < 0) != ({divisor} < 0))) ? 1 : 0))"
    )


def floor_remainder(text, divisor, scalar, width):
    """``text % divisor``, whose sign is the divisor's."""
    if scalar in UNSIGNED_SCALARS:
        return f"({text} % {divisor})"
    if scalar in FLOAT_SCALARS:
        # Mojo corrects the exact remainder of the truncated quotient, as this does.
        return f"({text} - ({divisor} * floor({text} / {divisor})))"
    if width != 1:
        corrected = _corrected_lanes(text, divisor, scalar)
        return f"(({text} % {divisor}) + ({divisor} & {corrected}))"
    remainder = f"({text} % {divisor})"
    if divisor.isdigit():
        return f"({remainder} + (({remainder} < 0) ? {divisor} : 0))"
    return (
        f"({remainder} + ((({remainder} != 0) && "
        f"(({text} < 0) != ({divisor} < 0))) ? {divisor} : 0))"
    )


def _operands(converter, call, names):
    """``(texts, scalar, width)`` of operands that share one type, or a reason they have none."""
    nodes = [call.argument(index, name) for index, name in enumerate(names)]
    if any(node is None for node in nodes):
        return "an operand is missing"
    types = [converter.expression_type(node) for node in nodes]
    typed = [kind for kind in types if kind not in {"int literal", "float literal"}]
    shapes = {scalar_and_width(kind) for kind in typed or types}
    if None in shapes or len(shapes) != 1:
        return "the type of its operands is not known"
    return ([converter.generate_expression(node) for node in nodes], *shapes.pop())


def _rule(names, write, scalars=None, repeats=True, result=None):
    """A rule for ``write(texts, scalar, width)``, which returns the text or ``None`` for an operand it has none for."""

    def rule(converter, call):
        operands = _operands(converter, call, names)
        if isinstance(operands, str):
            return converter.refuse_library_call(call, operands)
        texts, scalar, width = operands
        if scalars is not None and scalar not in scalars:
            return converter.refuse_library_call(call, f"its operands are {scalar}")
        if repeats and not converter.repeatable(*call.arguments):
            return converter.refuse_library_call(call, _TWICE)
        text = write(texts, scalar, width)
        if text is None:
            return converter.refuse_library_call(
                call, f"CrossGL has no expression for it on {width} {scalar} values"
            )
        return text, vector_type(result or scalar, width)

    return rule


_INTEGERS = {**SIGNED_SCALARS, **UNSIGNED_SCALARS}
_NUMBERS = {**_INTEGERS, **FLOAT_SCALARS}


def _align_down(texts, scalar, width):
    quotient = floor_quotient(*texts, scalar, width)
    return quotient and f"({quotient} * {texts[1]})"


def _ceiling_quotient(texts, scalar, width):
    text, divisor = texts
    if scalar in FLOAT_SCALARS:
        # Mojo negates the floor of the quotient by the negated divisor, which is the ceiling.
        return f"ceil({text} / {divisor})"
    if width != 1:
        return None
    if scalar in UNSIGNED_SCALARS:
        return f"(({text} / {divisor}) + ((({text} % {divisor}) != 0u) ? 1u : 0u))"
    return (
        f"(({text} / {divisor}) + (((({text} % {divisor}) != 0) && "
        f"(({text} < 0) == ({divisor} < 0))) ? 1 : 0))"
    )


def _align_up(texts, scalar, width):
    quotient = _ceiling_quotient(texts, scalar, width)
    return quotient and f"({quotient} * {texts[1]})"


def _divmod(converter, call):
    parameters = ("numerator", "denominator")
    operands = _operands(converter, call, parameters)
    if isinstance(operands, str):
        return converter.refuse_library_call(call, operands)
    texts, scalar, width = operands
    if scalar == "float":
        # Only the requested element is emitted. Its arguments appear once.
        # A call can change the value of even a simple variable read by its
        # sibling. CrossGL does not specify the order of argument evaluation.
        nodes = [call.argument(i, key) for i, key in enumerate(parameters)]
        if not converter.repeatable(*nodes) and not any(
            converter.is_numeric_literal(node) for node in nodes
        ):
            return converter.refuse_library_call(
                call, "its operands would have an unspecified evaluation order"
            )
        names = ("divmodQuotient", "divmodRemainder")
        if any(converter.is_user_defined_function(name) for name in names):
            return converter.refuse_library_call(
                call, "a function of the program hides a divmod projection"
            )
        kind = vector_type(scalar, width)
        args = _float_operands(converter, call, parameters, texts, kind)
        return tuple(f"{name}({args})" for name in names), (kind, kind)
    if not converter.repeatable(*call.arguments):
        return converter.refuse_library_call(call, _TWICE)
    pair = (
        floor_quotient(*texts, scalar, width),
        floor_remainder(*texts, scalar, width),
    )
    if None in pair:
        return converter.refuse_library_call(
            call, f"CrossGL has no expression for it on {width} {scalar} values"
        )
    kind = vector_type(scalar, width)
    return pair, (kind, kind)


def _pair(write):
    """A rule for ``write(converter, text, width)``, the two values of a function of one 32-bit float vector."""

    def rule(converter, call):
        operands = _operands(converter, call, ("x",))
        if isinstance(operands, str):
            return converter.refuse_library_call(call, operands)
        (text,), scalar, width = operands
        kind = vector_type(scalar, width)
        if scalar != "float" or kind is None:
            return converter.refuse_library_call(
                call, f"CrossGL has no expression for it on {width} {scalar} values"
            )
        if not converter.repeatable(*call.arguments):
            return converter.refuse_library_call(call, _TWICE)
        return write(converter, text, width), (kind, kind)

    return rule


# Mojo's ``frexp`` returns a zero for both zeros, and an infinity or a NaN with the exponent 0.
_FREXP = """    float {name}(float x) {{
        if (x == 0.0) {{ return 0.0; }}
        if (isinf(x) || isnan(x)) {{ return {special}; }}
        int exponent = 0;
        float mantissa = frexp(x, exponent);
        return {result};
    }}
"""
_FREXP_PARTS = {
    "mojo_frexp_mantissa": ("x", "mantissa"),
    "mojo_frexp_exponent": ("0.0", "float(exponent)"),
}


def _mantissa_and_exponent(converter, text, width):
    values = []
    for stem, (special, result) in _FREXP_PARTS.items():
        name = converter.library_function(
            stem, lambda name: _FREXP.format(name=name, special=special, result=result)
        )
        if width == 1:
            values.append(f"{name}({text})")
        else:
            lanes = ", ".join(f"{name}({text}.{lane})" for lane in "xyzw"[:width])
            values.append(f"vec{width}({lanes})")
    return tuple(values)


def _whole_and_rest(_converter, text, _width):
    return f"trunc({text})", f"({text} - trunc({text}))"


def _is_close(converter, call):
    operands = _operands(converter, call, ("a", "b"))
    if isinstance(operands, str):
        return converter.refuse_library_call(call, operands)
    (left, right), scalar, width = operands
    if scalar not in {"float", "double"} or width != 1:
        return converter.refuse_library_call(
            call, f"CrossGL has no expression for it on {width} {scalar} values"
        )
    if not converter.repeatable(*call.arguments[:2]):
        return converter.refuse_library_call(call, _TWICE)
    symmetrical = converter.compile_time_bool(
        call.named_parameters.get("symmetrical"), True
    )
    equal_nan = converter.compile_time_bool(
        call.named_arguments.get("equal_nan"), False
    )
    if symmetrical is None or equal_nan is None:
        return converter.refuse_library_call(
            call, "its 'symmetrical' or 'equal_nan' is not a literal"
        )
    absolute, relative = (
        converter.generate_expression(call.named_arguments.get(name, default))
        for name, default in (("atol", "1e-08"), ("rtol", "1e-05"))
    )
    absolute, relative = f"{scalar}({absolute})", f"{scalar}({relative})"
    if symmetrical:
        bound = f"max({absolute}, ({relative} * max(abs({left}), abs({right}))))"
        finite = [left, right]
    else:
        bound = f"({absolute} + ({relative} * abs({right})))"
        finite = [right]
    # An infinite or NaN operand is close only to its equal; a comparison with NaN is false.
    is_finite = " && ".join(f"!isinf({text}) && !isnan({text})" for text in finite)
    close = (
        f"({left} == {right}) || ({is_finite} && (abs({left} - {right}) <= {bound}))"
    )
    if equal_nan:
        close += f" || (isnan({left}) && isnan({right}))"
    return f"({close})", "bool"


def _ulp(texts, scalar, width):
    if scalar != "float" or width != 1:
        return None
    value = texts[0]
    bits = f"floatBitsToUint(abs({value}))"
    return (
        f"(({bits} >= 0x7F800000u) ? abs({value}) : (({bits} == 0x7F7FFFFFu) ? "
        f"uintBitsToFloat(0x73800000u) : (uintBitsToFloat({bits} + 1u) - abs({value}))))"
    )


def _wide_product(texts, scalar, width):
    if width != 1:
        return None
    wide = "int64_t" if scalar == "int" else "uint64_t"
    return f"({wide}({texts[0]}) * {wide}({texts[1]}))"


def _mulwide(converter, call):
    value = _rule(("a", "b"), _wide_product, {"int", "uint"}, repeats=False)(
        converter, call
    )
    return value[0], {"int": "int64_t", "uint": "uint64_t"}.get(value[1])


def _constant(bits, name):
    def rule(converter, call):
        scalar = converter.compile_time_dtype(call.parameter(0, "dtype"))
        if scalar != "float":
            return converter.refuse_library_call(
                call, f"CrossGL writes {name} from the bits of a 32-bit float only"
            )
        return f"uintBitsToFloat({bits})", "float"

    return rule


def _iota(converter, call):
    scalar = converter.compile_time_dtype(call.parameter(0, "dtype"))
    width = converter.compile_time_integer(call.parameter(1, "width"))
    kind = vector_type(scalar, width) if scalar and width else None
    if kind is None or len(call.arguments) > 1:
        return converter.refuse_library_call(
            call, "it is not a vector of up to four components"
        )
    offset = call.argument(0, "offset")
    if not converter.repeatable(offset):
        return converter.refuse_library_call(call, _TWICE)
    base = (
        f"{scalar}({'0' if offset is None else converter.generate_expression(offset)})"
    )
    if width == 1:
        return base, kind
    lanes = ", ".join(f"({base} + {scalar}({lane}))" for lane in range(width))
    return f"{kind}({lanes})", kind


def _scalb(converter, call):
    parameters = ("arg0", "arg1")
    operands = _operands(converter, call, parameters)
    if isinstance(operands, str):
        return converter.refuse_library_call(call, operands)
    texts, scalar, width = operands
    if scalar != "float":
        return converter.refuse_library_call(
            call,
            "the importer supports Float32 values only for a floating-point exponent",
        )
    kind = vector_type(scalar, width)
    args = _float_operands(converter, call, parameters, texts, kind)
    return f"scalb({args})", kind


def _float_operands(converter, call, parameters, texts, kind):
    """Give literals the width and element type of the nonliteral operand."""
    return ", ".join(
        (
            f"{kind}({text})"
            if converter.expression_type(call.argument(index, key))
            in {"int literal", "float literal"}
            else text
        )
        for index, (key, text) in enumerate(zip(parameters, texts))
    )


MATH_RULES = {
    "align_down": _rule(("value", "alignment"), _align_down, _INTEGERS),
    "align_up": _rule(("value", "alignment"), _align_up, _INTEGERS),
    "ceildiv": _rule(("numerator", "denominator"), _ceiling_quotient, _NUMBERS),
    "divmod": _divmod,
    "frexp": _pair(_mantissa_and_exponent),
    "gamma": _rule(
        ("x",),
        lambda texts, scalar, width: f"tgamma({texts[0]})",
        {"float"},
        repeats=False,
    ),
    "inf": _constant("0x7F800000u", "an infinity"),
    "iota": _iota,
    "isclose": _is_close,
    "modf": _pair(_whole_and_rest),
    "mulwide": _mulwide,
    "nan": _constant("0x7FC00000u", "a NaN"),
    "recip": _rule(
        ("x",),
        lambda texts, scalar, width: f"(1.0 / {texts[0]})",
        FLOAT_SCALARS,
        repeats=False,
    ),
    "scalb": _scalb,
    "ulp": _rule(("x",), _ulp, FLOAT_SCALARS),
}
