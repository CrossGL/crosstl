"""Slang ``frexp`` and ``modf`` that write a variable of another type.

Slang declares ``modf(T x, out T ip)`` and ``frexp(T x, out int exp)``, with vectors of the same shape. HLSL takes the
exponent in a floating-point variable and the whole part in an integer one, so CrossGL programs from HLSL do too, and
slangc finds no overload for them. Such a call goes through a function that calls the built-in with a variable of its
own type and converts what it wrote, as the source language does when it copies an ``out`` argument back.
"""

from __future__ import annotations

import re

from .slang_core_functions import _slang_type

__all__ = ["generate_slang_frexp_modf_call"]

_VALUE = re.compile(r"(half|float|double)([234]?)")
_WRITTEN = re.compile(
    r"(half|float|double|int|uint|int16_t|uint16_t|int64_t|uint64_t)([234]?)"
)


def generate_slang_frexp_modf_call(codegen, callee, arguments):
    """The call of ``callee`` through a converting function, or ``None`` when Slang has an overload for it."""
    if callee not in ("frexp", "modf") or len(arguments) != 2:
        return None
    value_type, written_type = (_slang_type(codegen, a) or "" for a in arguments)
    value = _VALUE.fullmatch(value_type)
    written = _WRITTEN.fullmatch(written_type)
    if value is None or written is None or value[2] != written[2]:
        return None
    native = f"int{value[2]}" if callee == "frexp" else value_type
    if written_type == native:
        return None
    name = codegen.helper_function_name(f"cgl_{callee}_{value_type}_{written_type}")
    codegen.register_helper_function(
        name,
        f"{value_type} {name}({value_type} value, out {written_type} written)\n"
        "{\n"
        f"    {native} part;\n"
        f"    {value_type} result = {callee}(value, part);\n"
        f"    written = {written_type}(part);\n"
        "    return result;\n"
        "}",
    )
    rendered = [codegen.generate_expression_without_expected(arg) for arg in arguments]
    return f"{name}({', '.join(rendered)})"
