"""The numbers of Mojo's library: ``from math import pi, tau as turn``, ``math.e`` and ``Float32.MAX_FINITE``."""

import math
import re

from .mojo_compile_time import compile_time_text

__all__ = ["imported_math_constants", "scalar_limit"]

_MODULES = frozenset(
    {"math", "std.math", "math.constants", "std.math.constants", "math.math"}
)
_CONSTANTS = {
    "pi": math.pi,
    "tau": math.tau,
    "e": math.e,
    "log2e": 1 / math.log(2),
}


def imported_math_constants(program):
    """The spelling of each imported constant of ``program``, mapped to its value and type in CrossGL."""
    found = {}
    for node in getattr(program, "includes", None) or []:
        module = getattr(node, "module_name", None)
        items = getattr(node, "items", None) or []
        if module in _MODULES:
            if not items:
                prefix = getattr(node, "alias", None) or module
                found.update((f"{prefix}.{name}", name) for name in _CONSTANTS)
            for item in items:
                name, _as, alias = str(item).partition(" as ")
                if name.strip() == "*":
                    found.update((known, known) for known in _CONSTANTS)
                elif name.strip() == "constants":
                    prefix = alias.strip() or "constants"
                    found.update((f"{prefix}.{known}", known) for known in _CONSTANTS)
                elif name.strip() in _CONSTANTS:
                    found[alias.strip() or name.strip()] = name.strip()
        elif module == "std":
            for item in items:
                name, _as, alias = str(item).partition(" as ")
                if name.strip() == "math":
                    prefix = alias.strip() or "math"
                    found.update((f"{prefix}.{known}", known) for known in _CONSTANTS)
    return {
        spelling: (repr(_CONSTANTS[name]), "float literal")
        for spelling, name in found.items()
    }


_LIMITS = {"MAX", "MIN", "MAX_FINITE", "MIN_FINITE"}
_LARGEST = {
    "float": "3.4028234663852886e+38",
    "float16_t": "65504.0",
    "half": "65504.0",
    "double": "1.7976931348623157e+308",
}
_INTEGER = re.compile(r"(u?)int(8|16|64)?(?:_t)?|([iu])(8|16)")


def scalar_limit(converter, node):
    """The CrossGL ``(text, type)`` of ``Float32.MAX_FINITE`` or ``Int32.MIN``, else ``None``.

    ``Int`` is as wide as the importer reads it, so that a variable which starts at ``Int.MAX`` holds that value.
    """
    if type(node).__name__ != "MemberAccessNode" or node.member not in _LIMITS:
        return None
    text = compile_time_text(node.object)
    if text is None or converter.is_scoped_value_name(text):
        return None
    if text.isidentifier() and text not in converter.type_map:
        return None
    scalar, lowest = converter.map_type(text), node.member.startswith("MIN")
    if scalar in _LARGEST:
        if node.member in ("MAX", "MIN"):
            if scalar != "float":
                return None
            infinity = "uintBitsToFloat(0x7F800000u)"
            return f"(-{infinity})" if lowest else infinity, scalar
        number = f"{'-' if lowest else ''}{_LARGEST[scalar]}"
        return (f"({number})" if scalar == "float" else f"{scalar}({number})"), scalar
    match = _INTEGER.fullmatch(scalar or "")
    if match is None:
        return None
    unsigned = "u" in (match[1], match[3])
    bits = int(match[2] or match[4] or 32)
    if unsigned:
        number = "0" if lowest else str((1 << bits) - 1)
    else:
        number = str((1 << (bits - 1)) - 1)
        number = f"(-{number} - 1)" if lowest and bits != 64 else number
    if bits == 32:
        return (f"{number}u" if unsigned else number), scalar
    if bits == 64:
        number += "ul" if unsigned else "l"
        number = f"(-{number} - 1l)" if lowest and not unsigned else number
    return f"{scalar}({number})", scalar
