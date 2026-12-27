"""glam's spellings of the generator's vector and matrix types.

The generator names a vector ``Vec3<f32>`` and a matrix ``Mat4<f32>`` while it works out types. rust-gpu shaders
use glam (re-exported as ``spirv_std::glam``), which has one type per element type and size: ``Vec3``, ``DVec3``,
``IVec3``, ``UVec3`` and ``BVec3`` for vectors and the square ``Mat2``-``Mat4`` and ``DMat2``-``DMat4`` for matrices.
spirv-std 0.11 enables glam's ``f64``, ``i32`` and ``u32`` features only. A vector of another number type gets glam's name
and a definition (:mod:`.rust_vector_types`), and so does a matrix that is not square (:mod:`.rust_rectangular_matrices`).
A matrix that is not of floats is refused.
"""

from __future__ import annotations

import re

from ..refusals import RustRefusal
from .rust_vector_types import EXTRA_VECTOR_PREFIXES

# A square matrix, before or after glam names it. Its default is the identity matrix, not zero.
GLAM_MATRIX = re.compile(r"D?Mat([234])(?:x\1)?(?:<\w+>)?")
# glam names a matrix's columns x_axis, y_axis, z_axis and w_axis.
GLAM_AXES = ("x_axis", "y_axis", "z_axis", "w_axis")
_VECTOR_PREFIXES = {
    "f32": "",
    "f64": "D",
    "i32": "I",
    "u32": "U",
    "bool": "B",
    **EXTRA_VECTOR_PREFIXES,
}
_MATRIX_PREFIXES = {"f32": "", "f64": "D"}
# ``Vec3<f32>`` and ``Vec3::<f32>::new``, the type argument a scalar, after a character that cannot continue a path
# segment, so ``MyVec3<f32>`` and ``glam::Vec3`` paths are left alone.
_GENERIC = re.compile(
    r"(?<![\w:])(?P<kind>Vec|Mat)(?P<shape>[234](?:x[234])?)(?P<turbofish>::)?<(?P<scalar>\w+)>"
)


def glam_vector_prefix(scalar: str) -> str:
    """The prefix of the name of a vector of ``scalar``: ``I`` for ``i32``."""
    return _VECTOR_PREFIXES[scalar]


def glam_spelling(code: str) -> str:
    """``code`` with every generator vector and matrix type written as glam's type; refuses a scalar glam lacks."""

    def replace(match: re.Match[str]) -> str:
        kind, shape, scalar = match["kind"], match["shape"], match["scalar"]
        if kind == "Vec":
            prefix = _VECTOR_PREFIXES.get(scalar)
            if prefix is None or "x" in shape:
                raise RustRefusal(
                    f"type: spirv-std's glam has no vector of {scalar} (Vec{shape}<{scalar}>); rust-gpu shaders "
                    "have vectors of numbers and Booleans"
                )
        else:
            prefix = _MATRIX_PREFIXES.get(scalar)
            if prefix is None:
                raise RustRefusal(
                    f"type: glam has no {shape} matrix of {scalar} (Mat{shape}<{scalar}>); rust-gpu shaders have "
                    "f32 and f64 matrices"
                )
        return f"{prefix}{kind}{shape}"

    return _GENERIC.sub(replace, code)
