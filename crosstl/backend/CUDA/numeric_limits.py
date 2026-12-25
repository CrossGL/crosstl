"""``std::numeric_limits`` of CUDA and HIP sources, as numbers.

``cuda::std::numeric_limits<T>::lowest()`` is a constant of the arithmetic type ``T`` (C++17 [numeric.limits.members]).
:func:`resolve_numeric_limits` puts its value in place of each member that a parsed program names, after the
instantiation of its templates has replaced ``T`` (:mod:`.template_instances`). A member of any other type, such as a
class template's own parameter, keeps its spelling.
"""

from __future__ import annotations

import re

from ..common_ast import FunctionCallNode, TypeAliasNode
from .minifloats import _PROGRAM_LISTS, _walk

__all__ = ["NUMERIC_LIMITS", "resolve_numeric_limits"]

NUMERIC_LIMITS = re.compile(
    r"(?:::)?(?:\s*\w+\s*::)*\s*numeric_limits\s*<\s*(?P<type>[^<>]*?)\s*>\s*::\s*(?P<member>\w+)"
)
_INTEGERS = {
    **{
        spelling: (bits, True)
        for bits, spellings in {
            8: ("char", "signed char", "int8_t"),
            16: ("short", "short int", "signed short", "int16_t"),
            32: ("int", "signed", "signed int", "int32_t"),
            64: ("long", "long int", "long long", "long long int", "signed long", "signed long long", "int64_t", "ptrdiff_t", "intptr_t"),  # fmt: skip
        }.items()
        for spelling in spellings
    },
    **{
        spelling: (bits, False)
        for bits, spellings in {
            8: ("unsigned char", "uchar", "uint8_t"),
            16: ("unsigned short", "unsigned short int", "ushort", "uint16_t"),
            32: ("unsigned", "unsigned int", "uint", "uint32_t"),
            64: ("unsigned long", "unsigned long int", "unsigned long long", "unsigned long long int", "ulong", "uint64_t", "size_t", "uintptr_t"),  # fmt: skip
        }.items()
        for spelling in spellings
    },
}
# Mantissa bits with the leading one, and the exponents of ``min()`` and ``max()`` as C++ counts them.
_FLOATS = {
    "float": (24, -125, 128),
    "double": (53, -1021, 1024),
    "__half": (11, -13, 16),
    "half": (11, -13, 16),
    "__nv_bfloat16": (8, -125, 128),
    "__hip_bfloat16": (8, -125, 128),
}
_QUALIFIERS = re.compile(r"\b(?:const|volatile|std|cuda|hip)\b|::")
# log10(2) as C++ uses it for the digits of a type.
_DECIMAL_DIGITS = 0.30102999566398120


def _integer(bits, signed, member):
    digits = bits - signed
    largest = (1 << digits) - 1
    lowest = -(1 << digits) if signed else 0
    return {
        "max": largest,
        "min": lowest,
        "lowest": lowest,
        "epsilon": 0,
        "round_error": 0,
        "infinity": 0,
        "quiet_NaN": 0,
        "denorm_min": 0,
        "digits": digits,
        "digits10": int(digits * _DECIMAL_DIGITS),
        "max_digits10": 0,
        "min_exponent": 0,
        "max_exponent": 0,
    }.get(member)


def _floating(digits, least, largest, member):
    greatest = (2.0 - 2.0 ** (1 - digits)) * 2.0 ** (largest - 1)
    return {
        "max": greatest,
        "lowest": -greatest,
        "min": 2.0 ** (least - 1),
        "epsilon": 2.0 ** (1 - digits),
        "round_error": 0.5,
        "infinity": "INFINITY",
        "quiet_NaN": "NAN",
        "denorm_min": 2.0 ** (least - digits),
        "digits": digits,
        "digits10": int((digits - 1) * _DECIMAL_DIGITS),
        "max_digits10": int(2 + digits * _DECIMAL_DIGITS),
        "min_exponent": least,
        "max_exponent": largest,
    }.get(member)


def _trait(member, integer, signed):
    return {
        "is_specialized": True,
        "is_bounded": True,
        "is_signed": signed,
        "is_integer": integer,
        "is_exact": integer,
        "is_iec559": not integer,
        "has_infinity": not integer,
        "has_quiet_NaN": not integer,
    }.get(member)


_CONSTANTS = frozenset(
    {"digits", "digits10", "max_digits10", "min_exponent", "max_exponent", "radix"}
)


def _expression(spelled, member):
    """The CUDA expression of ``member`` for the type ``spelled``, or ``None``."""
    if spelled in _INTEGERS:
        bits, signed = _INTEGERS[spelled]
        value, integer = _integer(bits, signed, member), True
    elif spelled in _FLOATS:
        value, integer, signed = _floating(*_FLOATS[spelled], member), False, True
    else:
        return None
    if member == "radix":
        value = 2
    if value is None:
        trait = _trait(member, integer, signed)
        return None if trait is None else str(trait).lower()
    if member in _CONSTANTS:
        return str(value)
    if integer:
        if value == -(1 << 63):
            text = "(-9223372036854775807LL - 1LL)"
        else:
            text = f"{value}{'' if signed else 'u'}{'ll' if bits == 64 else ''}"
            text = f"({text})" if value < 0 else text
            if value == -(1 << 31):
                text = "(-2147483647 - 1)"
    elif isinstance(value, str):
        text = value
    else:
        text = f"({value!r}{'' if spelled == 'double' else 'f'})"
    return f"({spelled}){text}"


def resolve_numeric_limits(program, parse) -> None:
    """Replace the members of ``numeric_limits`` in ``program`` by their values, in place.

    ``parse(source)`` gives the functions of a source text.
    """
    nodes = [
        node
        for field in (*_PROGRAM_LISTS, "global_variables", "typedefs", "structs")
        for item in getattr(program, field, None) or []
        for node in _walk(item)
        if hasattr(node, "__dict__")
    ]
    aliases = {
        node.name: str(node.alias_type)
        for node in nodes
        if isinstance(node, TypeAliasNode)
    }

    def resolved(value):
        call = isinstance(value, FunctionCallNode)
        name = value.name if call else value
        if not isinstance(name, str) or "numeric_limits" not in name:
            return value
        match = NUMERIC_LIMITS.fullmatch(name.strip())
        if match is None or (call and value.args):
            return value
        spelled = " ".join(match["type"].split())
        for _level in range(8):
            spelled = " ".join(_QUALIFIERS.sub(" ", spelled).split())
            if spelled not in aliases:
                break
            spelled = aliases[spelled]
        text = _expression(spelled, match["member"])
        if text is None:
            return value
        return parse(f"int f() {{ return {text}; }}")[0].body[0].value

    for node in nodes:
        for field, value in list(vars(node).items()):
            if isinstance(value, list):
                value[:] = [resolved(item) for item in value]
            elif field != "name" and isinstance(value, (str, FunctionCallNode)):
                changed = resolved(value)
                if changed is not value:
                    setattr(node, field, changed)
