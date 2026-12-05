"""Whether a std140 runtime array has the element stride of a CrossGL structured buffer.

The GLSL importer writes a storage block whose only member is a runtime array as a CrossGL structured buffer,
whose elements every generator lays out with std430 strides. std140 rounds the stride of every array up to a
multiple of 16 bytes (GLSL 4.60 section 7.6.2.2, rules 4, 5 and 9), so ``layout(std140) buffer B { float v[]; }``
places its elements 16 bytes apart where the structured buffer places them 4 bytes apart. Such a block keeps
its block form, which carries the std140 layout to the generators.
"""

import re

__all__ = ["std140_stride_is_std430_stride"]

_COMPONENT_BYTES = {
    "": 4,
    "i": 4,
    "u": 4,
    "b": 4,
    "d": 8,
    "i64": 8,
    "u64": 8,
    "f64": 8,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "f16": 2,
    "i16": 2,
    "u16": 2,
    "i8": 1,
    "u8": 1,
}
_VECTOR = re.compile(r"(?P<prefix>[a-z0-9]*?)vec(?P<width>[234])")
_MATRIX = re.compile(
    r"(?P<prefix>d|f16|f32|f64)?mat(?P<columns>[234])(?:x(?P<rows>[234]))?"
)
_MATRIX_COMPONENT_BYTES = {None: 4, "f32": 4, "d": 8, "f64": 8, "f16": 2}


def _vector_bytes(component_bytes, width):
    """The std430 array stride of a vector, which is its base alignment (rules 2, 3 and 4)."""
    return component_bytes * (2 if width == 2 else 4)


def std140_stride_is_std430_stride(type_name):
    """True when a runtime array of ``type_name`` has the same element stride under std140 and std430.

    Only a vector or matrix whose (column) vector is already aligned to 16 bytes qualifies. A scalar, a
    two-component 32-bit vector, a 16-bit vector, a structure or any type this module does not know keeps
    the block form, which is correct for every element type.
    """
    name = re.sub(r"\s+", "", str(type_name or ""))
    vector = _VECTOR.fullmatch(name)
    if vector is not None:
        component_bytes = _COMPONENT_BYTES.get(vector.group("prefix"))
        if component_bytes is None:
            return False
        return _vector_bytes(component_bytes, int(vector.group("width"))) % 16 == 0
    matrix = _MATRIX.fullmatch(name)
    if matrix is not None:
        component_bytes = _MATRIX_COMPONENT_BYTES[matrix.group("prefix")]
        rows = int(matrix.group("rows") or matrix.group("columns"))
        return _vector_bytes(component_bytes, rows) % 16 == 0
    return False
