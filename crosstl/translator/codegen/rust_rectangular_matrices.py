"""Matrices with different numbers of columns and rows in Rust output.

rust-gpu's glam has square matrices only. ``mat3x2`` is written as the glam name such a type would have, ``Mat3x2``,
and :func:`rectangular_matrix_definitions` adds a structure of that name with the members, constructors and
operators the generator uses on glam's own matrices: ``x_axis`` and the other columns, ``from_cols``,
``from_cols_array``, ``col``, ``transpose``, sums, differences, negation, scaling, and the products of GLSL 4.60
section 5.9. A program gets the shapes it names and those its transposes and products can produce.
"""

from __future__ import annotations

import re

from .rust_gpu_spelling import GLAM_AXES

_LANES = "xyzw"
_NAMED = re.compile(r"\b(?P<prefix>D?)Mat(?P<columns>[234])(?:x(?P<rows>[234]))?\b")

_DEFINITION = """
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct {name} {{
    {members}
}}

impl {name} {{
    pub const fn from_cols({parameters}) -> Self {{
        Self {{ {axes} }}
    }}

    pub const fn from_cols_array(m: &[{scalar}; {count}]) -> Self {{
        Self {{ {loaded} }}
    }}

    pub fn col(&self, index: usize) -> {column} {{
        match index {{ {selected} }}
    }}

    pub fn transpose(&self) -> {transposed} {{
        {transposed}::from_cols({swapped})
    }}
}}

impl core::ops::Neg for {name} {{
    type Output = Self;
    fn neg(self) -> Self {{
        Self {{ {negated} }}
    }}
}}

impl core::ops::Mul<{vector}> for {name} {{
    type Output = {column};
    fn mul(self, v: {vector}) -> {column} {{
        {applied}
    }}
}}

impl core::ops::Mul<{name}> for {scalar} {{
    type Output = {name};
    fn mul(self, m: {name}) -> {name} {{
        m * self
    }}
}}
"""

_BINARY = """
impl core::ops::{trait}<{operand}> for {name} {{
    type Output = Self;
    fn {method}(self, other: {operand}) -> Self {{
        Self {{ {columns} }}
    }}
}}

impl core::ops::{trait}Assign<{operand}> for {name} {{
    fn {method}_assign(&mut self, other: {operand}) {{
        *self = *self {operator} other;
    }}
}}
"""

_PRODUCT = """
impl core::ops::Mul<{right}> for {left} {{
    type Output = {result};
    fn mul(self, other: {right}) -> {result} {{
        {result}::from_cols({columns})
    }}
}}
"""


_PRODUCT_ASSIGNMENT = """
impl core::ops::MulAssign<{right}> for {left} {{
    fn mul_assign(&mut self, other: {right}) {{
        *self = *self * other;
    }}
}}
"""


def _name(prefix, shape):
    columns, rows = shape
    return f"{prefix}Mat{columns}" + ("" if columns == rows else f"x{rows}")


def _definition(prefix, shape):
    columns, rows = shape
    name, scalar = _name(prefix, shape), "f64" if prefix else "f32"
    column, axes = f"{prefix}Vec{rows}", GLAM_AXES[:columns]
    loaded = [
        f"{axis}: {column}::new({', '.join(f'm[{index * rows + row}]' for row in range(rows))})"
        for index, axis in enumerate(axes)
    ]
    swapped = [
        f"{prefix}Vec{columns}::new({', '.join(f'self.{axis}.{lane}' for axis in axes)})"
        for lane in _LANES[:rows]
    ]
    text = _DEFINITION.format(
        name=name,
        scalar=scalar,
        column=column,
        vector=f"{prefix}Vec{columns}",
        transposed=_name(prefix, (rows, columns)),
        count=columns * rows,
        members="\n    ".join(f"pub {axis}: {column}," for axis in axes),
        parameters=", ".join(f"{axis}: {column}" for axis in axes),
        axes=", ".join(axes),
        loaded=", ".join(loaded),
        selected=", ".join(
            f"{index if index + 1 < columns else '_'} => self.{axis}"
            for index, axis in enumerate(axes)
        ),
        swapped=", ".join(swapped),
        negated=", ".join(f"{axis}: -self.{axis}" for axis in axes),
        applied=" + ".join(
            f"self.{axis} * v.{lane}" for axis, lane in zip(axes, _LANES)
        ),
    )
    for trait, operand, operator in (
        ("Add", name, "+"),
        ("Sub", name, "-"),
        ("Mul", scalar, "*"),
        ("Div", scalar, "/"),
    ):
        text += _BINARY.format(
            trait=trait,
            method=trait.lower(),
            operand=operand,
            operator=operator,
            name=name,
            columns=", ".join(
                f"{axis}: self.{axis} {operator} other"
                + (f".{axis}" if operand == name else "")
                for axis in axes
            ),
        )
    return text


def _closure(shapes):
    """``shapes`` with every shape a transpose or a product of them has."""
    found = set(shapes)
    while True:
        new = {(rows, columns) for columns, rows in found}
        new |= {
            (right[0], left[1])
            for left in found
            for right in found
            if left[0] == right[1]
        }
        if new <= found:
            return sorted(found)
        found |= new


def rectangular_matrix_definitions(code: str) -> str:
    """The Rust definitions of the matrices named in ``code`` that glam lacks, or an empty string."""
    text = ""
    for prefix in ("", "D"):
        shapes = {
            (int(match["columns"]), int(match["rows"] or match["columns"]))
            for match in _NAMED.finditer(code)
            if match["prefix"] == prefix
        }
        if all(columns == rows for columns, rows in shapes):
            continue
        shapes = _closure(shapes)
        rectangular = [shape for shape in shapes if shape[0] != shape[1]]
        text += "".join(_definition(prefix, shape) for shape in rectangular)
        for left in shapes:
            for right in shapes:
                if left[0] != right[1] or (
                    left not in rectangular and right not in rectangular
                ):
                    continue
                names = {"left": _name(prefix, left), "right": _name(prefix, right)}
                text += _PRODUCT.format(
                    **names,
                    result=_name(prefix, (right[0], left[1])),
                    columns=", ".join(
                        f"self * other.{axis}" for axis in GLAM_AXES[: right[0]]
                    ),
                )
                if (right[0], left[1]) == left:
                    text += _PRODUCT_ASSIGNMENT.format(**names)
    return text
