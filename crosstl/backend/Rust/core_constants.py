"""``core``'s constants of the number types, and those of ``core::f32::consts``, as CrossGL literals.

``f32::MAX`` is an associated constant of the type, ``core::f32::MAX`` the older constant of the module with its name,
and ``core::f32::consts::PI`` a constant of its ``consts`` module; ``std`` spells the same paths. A ``use`` may name a
constant (``use core::f32::consts::PI;``), rename it, name the module (``use core::f32::consts;``), or import all of it
(``use core::f32::consts::*;``), where a constant of the program with that name is the one meant (The Rust Reference,
"Name resolution").

A value of ``f32`` is the shortest decimal that rounds to it, and infinities and NaN, which CrossGL has no literals
for, are given by their bits.
"""

from __future__ import annotations

import math
import re
import struct

__all__ = ["RustCoreConstantMixin"]

_PATH = re.compile(
    r"^(?:(?:core|std|libm|spirv_std::num_traits)::)?(?:primitive::)?"
    r"(?P<type>[iuf](?:8|16|32|64|size))::(?P<consts>consts::)?(?P<name>[A-Z][A-Z0-9_]*)$"
)
_MODULE = re.compile(r"^(?:core|std)::f(?:32|64)::consts$")
_GLOB = re.compile(r"^(?:core|std)::(?P<type>f32|f64)::consts::\*$")
_CONSTS = {
    "PI": math.pi,
    "TAU": math.tau,
    "E": math.e,
    "SQRT_2": math.sqrt(2),
    "FRAC_1_SQRT_2": 0.707106781186547524400844362104849039,
    "FRAC_1_PI": 0.318309886183790671537767526745028724,
    "FRAC_2_PI": 0.636619772367581343075535053490057448,
    "FRAC_2_SQRT_PI": 1.12837916709551257389615890312154517,
    "FRAC_PI_2": math.pi / 2,
    "FRAC_PI_3": 1.04719755119659774615421446109316763,
    "FRAC_PI_4": math.pi / 4,
    "FRAC_PI_6": 0.52359877559829887307710723054658381,
    "FRAC_PI_8": math.pi / 8,
    "LN_2": math.log(2),
    "LN_10": math.log(10),
    "LOG2_E": 1.44269504088896340735992468100189214,
    "LOG2_10": 3.32192809488736234787031942948939018,
    "LOG10_E": 0.434294481903251827651128918916605082,
    "LOG10_2": 0.301029995663981195213738894724493027,
}
_FLOATS = {
    "f32": {
        "MAX": "3.4028234663852886e38",
        "MIN": "(-3.4028234663852886e38)",
        "MIN_POSITIVE": "1.1754944e-38",
        "EPSILON": "1.1920929e-7",
        "INFINITY": "uintBitsToFloat(0x7f800000u)",
        "NEG_INFINITY": "uintBitsToFloat(0xff800000u)",
        "NAN": "uintBitsToFloat(0x7fc00000u)",
        "DIGITS": "6u",
        "MANTISSA_DIGITS": "24u",
        "RADIX": "2u",
    },
    "f64": {
        "MAX": "1.7976931348623157e308",
        "MIN": "(-1.7976931348623157e308)",
        "MIN_POSITIVE": "2.2250738585072014e-308",
        "EPSILON": "2.220446049250313e-16",
        "INFINITY": "uint64BitsToDouble(0x7ff0000000000000ul)",
        "NEG_INFINITY": "uint64BitsToDouble(0xfff0000000000000ul)",
        "NAN": "uint64BitsToDouble(0x7ff8000000000000ul)",
        "DIGITS": "15u",
        "MANTISSA_DIGITS": "53u",
        "RADIX": "2u",
    },
}
_EXTREMES = frozenset({"MAX", "MIN", "INFINITY", "NEG_INFINITY", "NAN"})
_COUNTS = frozenset({"DIGITS", "MANTISSA_DIGITS", "RADIX", "BITS"})
# rust-gpu's targets have 32-bit addresses.
_WIDTHS = {"8": 8, "16": 16, "32": 32, "size": 32, "64": 64}


def _shortest_f32(value):
    """The shortest decimal that reads as the ``f32`` nearest to ``value``."""
    rounded = struct.unpack("f", struct.pack("f", value))[0]
    for digits in range(6, 10):
        text = f"{rounded:.{digits}g}"
        if struct.unpack("f", struct.pack("f", float(text)))[0] == rounded:
            break
    return text


def _integer(type_name, name):
    width, signed = _WIDTHS[type_name[1:]], type_name[0] == "i"
    if name == "BITS":
        return f"{width}u"
    if name not in {"MAX", "MIN"}:
        return None
    suffix = {32: "u", 64: "ul"}.get(width, "") if not signed else ""
    if name == "MAX":
        suffix = "l" if signed and width == 64 else suffix
        return f"{2 ** (width - signed) - 1}{suffix}"
    if not signed:
        return f"0{suffix}"
    if width == 64:
        # The magnitude alone does not fit.
        return "(-9223372036854775807l - 1l)"
    if width == 32:
        # Nor does this one: ``2147483648`` is a 64-bit literal.
        return "(-2147483647 - 1)"
    return f"(-{2 ** (width - 1)})"


def _constant(path):
    """``(type, CrossGL text)`` of the constant that ``path`` names, or ``None``."""
    match = _PATH.match(path)
    if match is None:
        return None
    type_name, name = match["type"], match["name"]
    if match["consts"]:
        if type_name[0] != "f" or name not in _CONSTS or type_name not in _FLOATS:
            return None
        value = _CONSTS[name]
        return type_name, _shortest_f32(value) if type_name == "f32" else repr(value)
    if type_name[0] == "f":
        text = _FLOATS.get(type_name, {}).get(name)
    else:
        text = _integer(type_name, name)
    return None if text is None else ("u32" if name in _COUNTS else type_name, text)


class RustCoreConstantMixin:
    """Members of ``RustToCrossGLConverter`` for the constants of ``core`` (module docstring)."""

    def register_imported_constants(self, path, alias=None):
        """Remember what ``use core::f32::consts::PI``, ``::*`` or the module itself brings into scope."""
        path = str(path)
        if _MODULE.match(path):
            self.imported_module_aliases[alias or "consts"] = path
            return
        match = _GLOB.match(path)
        if match is None:
            if _constant(path) is not None:
                self.imported_constants[path.rsplit("::", 1)[-1]] = path
        else:
            for name in _CONSTS:
                self.imported_constants.setdefault(name, f"{path[:-1]}{name}")

    @staticmethod
    def vector_extreme(mapped_type, name):
        """Each component of glam's ``Vec3::MAX``, ``IVec2::MIN``, ``Vec4::NAN`` and the like, or ``None``."""
        scalar = {"v": "f32", "d": "f64", "i": "i32", "u": "u32"}.get(mapped_type[0])
        if scalar is None or name not in _EXTREMES:
            return None
        constant = _constant(f"{scalar}::{name}")
        return None if constant is None else constant[1]

    def core_constant(self, value):
        """``(Rust type, CrossGL text)`` of the constant of ``core`` that ``value`` names, or ``None``."""
        if not isinstance(value, str):
            return None
        if "::" in value:
            return _constant(self.resolve_imported_module_path(value))
        path = self.imported_type_aliases.get(value) or self.imported_constants.get(
            value
        )
        if path is None or self.lookup_direct_value_type(value) is not None:
            return None
        if any(value in scope for scope in self.name_alias_scopes):
            return None
        return _constant(path)

    def declare_local_constant(self, node):
        """The CrossGL name of the constant ``node`` of a block, which its name means to the end of the block.

        It is never the name of an imported constant or of an item of the program: the statements of the block can
        be written beside those behind it, where that name has its other meaning again.
        """
        name = node.name
        if self.local_aliasing_enabled():
            name = self.local_alias(
                name, [*self.imported_constants, *self.value_type_scopes[0]]
            )
            self._hide_local(node.name)
            self.current_name_alias_scope()[node.name] = name
            self.add_value_type(name, node.vtype)
        return name
