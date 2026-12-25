"""Infinities and NaNs among SPIR-V's floating-point constants.

``spirv-dis`` writes them as hexadecimal numbers one power of two above the largest finite value of their type:
``0x1p+128`` is the binary32 infinity and ``0x1.8p+128`` the quiet NaN, whose digits are its fraction bits. Read as
numbers these are finite and too large for the type. CrossGL has the names ``INFINITY`` and ``NAN``, and ``asfloat``
for the other binary32 NaNs. SPIR-V does not keep the fraction bits of a NaN through a conversion, so a half or double
NaN is ``NAN`` converted.
"""

import re

__all__ = ["special_float_literal"]

_SPECIAL = re.compile(r"([+-]?)0x1(?:\.([0-9a-f]+))?p\+(\d+)", re.IGNORECASE)
_EXPONENTS = {"half": 16, "float": 128, "double": 1024}


def special_float_literal(type_name, text):
    """CrossGL for the constant ``text`` of the float type ``type_name``, or ``None`` where it is a finite number."""
    match = _SPECIAL.fullmatch(text)
    if match is None or int(match.group(3)) < _EXPONENTS[type_name]:
        return None
    sign = "-" if match.group(1) == "-" else ""
    fraction = int((match.group(2) or "0").ljust(6, "0")[:6], 16) >> 1
    if not fraction:
        if type_name == "double":
            return f"{sign}1e+309"
        return f"{sign}INFINITY" if type_name == "float" else f"half({sign}INFINITY)"
    if type_name != "float":
        return f"{type_name}(NAN)"
    bits = (0x80000000 if sign else 0) | 0x7F800000 | fraction
    return "NAN" if bits == 0x7FC00000 else f"asfloat(0x{bits:08x}u)"
