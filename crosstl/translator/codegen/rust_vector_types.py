"""Vectors of 8-, 16- and 64-bit integers and of 16-bit floats in Rust output.

glam has vectors of 8-, 16- and 64-bit integers behind features that spirv-std does not enable, and none of ``f16``.
Such a vector is written with the name glam gives it, ``I16Vec4`` (``F16Vec4`` for ``f16``), and
:func:`vector_definitions` adds a structure of that name with the members, constructors and operators the generator
uses on glam's own vectors. Like glam's, it is aligned to its component and has no padding.
"""

from __future__ import annotations

import re

__all__ = ["EXTRA_VECTOR_PREFIXES", "EXTRA_VECTOR_TYPES", "vector_definitions"]

# Rust component -> prefix of the vector's name.
EXTRA_VECTOR_PREFIXES = {
    "i8": "I8",
    "u8": "U8",
    "i16": "I16",
    "u16": "U16",
    "i64": "I64",
    "u64": "U64",
    "f16": "F16",
}
_SPELLED = (
    ("char", "int8", "int8_t", "i8vec"),
    ("uchar", "uint8", "uint8_t", "u8vec"),
    ("short", "int16", "int16_t", "min16int", "i16vec"),
    ("ushort", "uint16", "uint16_t", "min16uint", "u16vec"),
    ("long", "int64", "int64_t", "i64vec"),
    ("ulong", "uint64", "uint64_t", "u64vec"),
    ("half", "float16", "float16_t", "min16float", "f16vec"),
)
# CrossGL spelling -> the generator's type: ``short3``, ``i16vec3`` and ``vec3<i16>`` are ``Vec3<i16>``.
EXTRA_VECTOR_TYPES = {
    spelling: f"Vec{lanes}<{component}>"
    for component, names in zip(EXTRA_VECTOR_PREFIXES, _SPELLED)
    for lanes in (2, 3, 4)
    for spelling in (
        f"vec{lanes}<{component}>",
        f"{component}{lanes}",
        *(f"{name}{lanes}" for name in names),
        *(f"vec{lanes}<{name}>" for name in names[:-1]),
    )
}

_LANES = "xyzw"
_COMPONENTS = {prefix: scalar for scalar, prefix in EXTRA_VECTOR_PREFIXES.items()}
_NAMED = re.compile(rf"\b(?P<prefix>{'|'.join(_COMPONENTS)})Vec(?P<lanes>[234])\b")
_ARITHMETIC = (
    ("Add", "+"),
    ("Sub", "-"),
    ("Mul", "*"),
    ("Div", "/"),
    ("Rem", "%"),
)
_BITWISE = (("BitAnd", "&"), ("BitOr", "|"), ("BitXor", "^"))
_SHIFTS = (("Shl", "<<"), ("Shr", ">>"))

_DEFINITION = """
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct {name} {{
    {members}
}}

impl {name} {{
    pub const fn new({parameters}) -> Self {{
        Self {{ {lanes} }}
    }}

    pub const fn splat(value: {scalar}) -> Self {{
        Self {{ {splat} }}
    }}

    pub fn component(self, index: usize) -> {scalar} {{
        match index {{ {selected} }}
    }}
}}
"""

_UNARY = """
impl core::ops::{trait} for {name} {{
    type Output = Self;
    fn {method}(self) -> Self {{
        Self {{ {values} }}
    }}
}}
"""

_BINARY = """
impl core::ops::{trait}<{operand}> for {name} {{
    type Output = Self;
    fn {method}(self, other: {operand}) -> Self {{
        Self {{ {values} }}
    }}
}}

impl core::ops::{trait}Assign<{operand}> for {name} {{
    fn {method}_assign(&mut self, other: {operand}) {{
        *self = *self {operator} other;
    }}
}}
"""


def _method(trait):
    return re.sub(r"(?<!^)(?=[A-Z])", "", trait).lower()


def _definition(prefix, count, code):
    name, scalar, lanes = f"{prefix}Vec{count}", _COMPONENTS[prefix], _LANES[:count]

    def each(form):
        return ", ".join(form.format(lane=lane) for lane in lanes)

    text = _DEFINITION.format(
        name=name,
        scalar=scalar,
        members="\n    ".join(f"pub {lane}: {scalar}," for lane in lanes),
        parameters=each("{lane}: " + scalar),
        lanes=", ".join(lanes),
        splat=each("{lane}: value"),
        selected=", ".join(
            f"{place if place + 1 < count else '_'} => self.{lane}"
            for place, lane in enumerate(lanes)
        ),
    )
    unary = [("Neg", "-")] if scalar[0] in "if" else []
    binary = [(*entry, name, "other.{lane}") for entry in _ARITHMETIC]
    binary += [(*entry, scalar, "other") for entry in _ARITHMETIC]
    if scalar[0] != "f":
        unary.append(("Not", "!"))
        binary += [(*entry, name, "other.{lane}") for entry in _BITWISE]
        binary += [(*entry, scalar, "other") for entry in _BITWISE]
        binary += [
            (*entry, count_type, "other")
            for entry in _SHIFTS
            for count_type in sorted({"i32", "u32", scalar})
        ]
        binary += [
            (*entry, f"{kind}Vec{count}", "other.{lane}")
            for entry in _SHIFTS
            for kind in ("I", "U", prefix)
        ]
    for trait, operator in unary:
        text += _UNARY.format(
            trait=trait,
            method=_method(trait),
            name=name,
            values=each("{lane}: " + operator + "self.{lane}"),
        )
    for trait, operator, operand, value in binary:
        if f" {operator} " not in code and f" {operator}= " not in code:
            continue
        text += _BINARY.format(
            trait=trait,
            method=_method(trait),
            name=name,
            operand=operand,
            operator=operator,
            values=each("{lane}: self.{lane} " + operator + " " + value),
        )
    return text


def vector_definitions(code: str) -> str:
    """The Rust definitions of the vectors named in ``code`` that spirv-std's glam lacks, or an empty string."""
    named = {(match["prefix"], int(match["lanes"])) for match in _NAMED.finditer(code)}
    return "".join(_definition(prefix, count, code) for prefix, count in sorted(named))
