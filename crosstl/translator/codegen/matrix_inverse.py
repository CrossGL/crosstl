"""The matrix ``inverse`` of GLSL as a function in HLSL and MSL, which declare none.

GLSL 4.60 section 8.6 leaves the inverse of a singular or poorly conditioned matrix undefined, so the function divides
the adjugate by the determinant whatever its size: a model matrix that scales by a thousandth has the determinant 1e-9
and an ordinary inverse. The adjugate of a 4x4 matrix comes from the twelve 2x2 minors of its upper and lower halves,
which the determinant shares.

``m[i][j]`` is an element of row ``i`` in HLSL and of column ``i`` in MSL. The inverse of the transpose is the
transpose of the inverse, so one text serves both.
"""

from __future__ import annotations

import re

__all__ = ["matrix_inverse_helper"]

_ADJUGATES = {
    2: (
        """
    {T} det = m00 * m11 - m01 * m10;
    r00 = m11;
    r01 = -m01;
    r10 = -m10;
    r11 = m00;
"""
    ),
    3: (
        """
    r00 = m11 * m22 - m12 * m21;
    r01 = m02 * m21 - m01 * m22;
    r02 = m01 * m12 - m02 * m11;
    r10 = m12 * m20 - m10 * m22;
    r11 = m00 * m22 - m02 * m20;
    r12 = m02 * m10 - m00 * m12;
    r20 = m10 * m21 - m11 * m20;
    r21 = m01 * m20 - m00 * m21;
    r22 = m00 * m11 - m01 * m10;
    {T} det = m00 * r00 + m01 * r10 + m02 * r20;
"""
    ),
    4: (
        """
    {T} a0 = m00 * m11 - m10 * m01;
    {T} a1 = m00 * m12 - m10 * m02;
    {T} a2 = m00 * m13 - m10 * m03;
    {T} a3 = m01 * m12 - m11 * m02;
    {T} a4 = m01 * m13 - m11 * m03;
    {T} a5 = m02 * m13 - m12 * m03;
    {T} b0 = m20 * m31 - m30 * m21;
    {T} b1 = m20 * m32 - m30 * m22;
    {T} b2 = m20 * m33 - m30 * m23;
    {T} b3 = m21 * m32 - m31 * m22;
    {T} b4 = m21 * m33 - m31 * m23;
    {T} b5 = m22 * m33 - m32 * m23;
    r00 = m11 * b5 - m12 * b4 + m13 * b3;
    r01 = m02 * b4 - m01 * b5 - m03 * b3;
    r02 = m31 * a5 - m32 * a4 + m33 * a3;
    r03 = m22 * a4 - m21 * a5 - m23 * a3;
    r10 = m12 * b2 - m10 * b5 - m13 * b1;
    r11 = m00 * b5 - m02 * b2 + m03 * b1;
    r12 = m32 * a2 - m30 * a5 - m33 * a1;
    r13 = m20 * a5 - m22 * a2 + m23 * a1;
    r20 = m10 * b4 - m11 * b2 + m13 * b0;
    r21 = m01 * b2 - m00 * b4 - m03 * b0;
    r22 = m30 * a4 - m31 * a2 + m33 * a0;
    r23 = m21 * a2 - m20 * a4 - m23 * a0;
    r30 = m11 * b1 - m10 * b3 - m12 * b0;
    r31 = m00 * b3 - m01 * b1 + m02 * b0;
    r32 = m31 * a1 - m30 * a3 - m32 * a0;
    r33 = m20 * a3 - m21 * a1 + m22 * a0;
    {T} det = a0 * b5 - a1 * b4 + a2 * b3 + a3 * b2 - a4 * b1 + a5 * b0;
"""
    ),
}


def matrix_inverse_helper(name, scalar, size, qualifiers=""):
    """The function ``name`` that inverts a ``size`` by ``size`` matrix of ``scalar``."""
    matrix = f"{scalar}{size}x{size}"
    body = _ADJUGATES[size].replace("{T}", scalar).strip("\n")
    body = re.sub(r"\b([mr])(\d)(\d)\b", r"\1[\2][\3]", body)
    return (
        f"{qualifiers}{matrix} {name}({matrix} m) {{\n"
        f"    {matrix} r;\n{body}\n    return r * ({scalar}(1.0) / det);\n}}\n"
    )
