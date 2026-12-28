"""The explicit layout of a SPIR-V storage block, checked against the std430 layout CrossGL gives storage buffers.

CrossGL lays a storage buffer out by GLSL's std430 rules unless it declares otherwise
(docs/source/adr/0005-default-buffer-layout.md), and the SPIR-V importer declares every ``StorageBuffer`` block, and
every ``Uniform`` block decorated ``BufferBlock``, as ``RWStructuredBuffer<Block>`` (or ``StructuredBuffer``) with no
layout of its own. SPIR-V spells the layout out: every member of the block and of each struct it holds has an
``Offset``, every array an ``ArrayStride`` and every matrix a ``MatrixStride`` (SPIR-V 1.6 section 2.16.2). glslang
writes std430 for ``layout(std430) buffer``, but other sources write other bytes:

* GLSL ``layout(offset = N)`` (GLSL 4.60 section 4.4.5) moves a block member: ``float a; layout(offset = 16) float
  b; float c;`` puts ``b`` at byte 16 and ``c`` at byte 20, where std430 puts them at 4 and 8;
* ``layout(std140) buffer`` pads every array element to 16 bytes;
* ``layout(scalar) buffer`` (GL_EXT_scalar_block_layout) and DXC's structured buffers align a ``vec3`` to 4 bytes.

The member types alone say none of this.

:func:`storage_block_placement` checks each decoration of a block against std430 (GLSL 4.60 section 7.6.2.2): a block
that matches it keeps the default layout, and a block whose own members sit at other std430-aligned offsets, in order,
imports those members with explicit offsets, which CrossGL spells ``@ offset(N)`` and every generator either reproduces
or refuses. A block that std430 does not produce is checked against the scalar layout, which is also that of HLSL's and
Slang's structured buffers, and std140; CrossGL declares it ``@buffer_layout(scalar)`` or ``@buffer_layout(std140)``.
Any other decoration is refused with :class:`SpirvBlockLayoutUnsupportedError`. A block holding a type these rules do
not size (an opaque or cooperative type) is left as it was.
"""

from __future__ import annotations

from .block_layout_import import SpirvBlockLayoutUnsupportedError

__all__ = ["device_block_layout", "storage_block_placement"]

# Bytes of each scalar the importer names (spirv_float_type_name and spirv_int_type_name).
_SCALAR_BYTES = {
    "float": 4,
    "int": 4,
    "uint": 4,
    "double": 8,
    "i64": 8,
    "u64": 8,
    "half": 2,
    "i16": 2,
    "u16": 2,
    "i8": 1,
    "u8": 1,
}


class _Unsized(ValueError):
    """A type the std430 rules do not size."""


class _Mismatch(ValueError):
    """A decoration std430 does not produce."""


def _align_to(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def _literal(operands):
    try:
        return int(str(operands[0]), 0)
    except (IndexError, ValueError):
        return None


class _Std430:
    def __init__(self, types, decorations, member_decorations, array_length):
        self.types = types
        self.decorations = decorations
        self.member_decorations = member_decorations
        self.array_length = array_length

    def member(self, struct_id, index, name):
        for member, decoration, operands in self.member_decorations.get(struct_id, ()):
            if str(member) == str(index) and decoration == name:
                return _literal(operands) if operands else True
        return None

    def type_decoration(self, type_id, name):
        for decoration, operands in self.decorations.get(type_id, ()):
            if decoration == name:
                return _literal(operands)
        return None

    def scalar(self, type_id):
        info = self.types.get(type_id, {})
        size = (
            _SCALAR_BYTES.get(info.get("name"))
            if info.get("kind") == "scalar"
            else None
        )
        if size is None:
            raise _Unsized(info.get("name") or info.get("kind") or type_id)
        return size

    def vector(self, scalar_size, count):
        """Size and alignment of an ``count``-component vector (rules 1-3)."""
        return scalar_size * count, scalar_size * (4 if count == 3 else count)

    def aggregate(self, alignment):
        """The alignment of an array, matrix or structure whose widest part has ``alignment``."""
        return alignment

    def shape(self, type_id, path, member=None):
        """``(size, alignment)`` of ``type_id`` under std430; ``member`` is the ``(struct, index)`` holding it."""
        info = self.types.get(type_id, {})
        kind = info.get("kind")
        if kind == "scalar":
            size = self.scalar(type_id)
            return size, size
        if kind == "vector":
            return self.vector(
                self.scalar(info.get("component_type")),
                int(info.get("component_count")),
            )
        if kind == "matrix":
            column = self.types.get(info.get("column_type"), {})
            if column.get("kind") != "vector":
                raise _Unsized(f"{path} matrix")
            scalar = self.scalar(column.get("component_type"))
            columns = int(info.get("column_count"))
            rows = int(column.get("component_count"))
            row_major = member is not None and self.member(*member, "RowMajor")
            vectors, components = (rows, columns) if row_major else (columns, rows)
            size, alignment = self.vector(scalar, components)
            alignment = self.aggregate(alignment)
            stride = _align_to(size, alignment)
            declared = None if member is None else self.member(*member, "MatrixStride")
            if declared is not None and declared is not True and declared != stride:
                raise _Mismatch(f"{path} has MatrixStride {declared}, not {stride}")
            return vectors * stride, alignment
        if kind in {"array", "runtime_array"}:
            size, alignment = self.shape(info.get("element_type"), f"{path}[]", member)
            alignment = self.aggregate(alignment)
            stride = _align_to(size, alignment)
            declared = self.type_decoration(type_id, "ArrayStride")
            if declared is not None and declared != stride:
                raise _Mismatch(f"{path} has ArrayStride {declared}, not {stride}")
            if kind == "runtime_array":
                return stride, alignment
            count = self.array_length(info.get("length_id"))
            if count is None:
                raise _Unsized(f"{path} array length")
            return count * stride, alignment
        if kind == "struct":
            size, alignment, _offsets = self.struct(type_id, path)
            return size, alignment
        if kind == "device_reference":
            return 8, 8
        raise _Unsized(kind or type_id)

    def struct(self, struct_id, path, root=False):
        """``(size, alignment, explicit_offsets)``; only a block (``root``) may move members to explicit offsets."""
        cursor = 0
        alignment = 1
        explicit = []
        for index, member_type in enumerate(
            self.types.get(struct_id, {}).get("member_types", ())
        ):
            where = f"{path}.{index}" if path else f"member {index}"
            size, member_alignment = self.shape(member_type, where, (struct_id, index))
            expected = _align_to(cursor, member_alignment)
            declared = self.member(struct_id, index, "Offset")
            offset = expected
            placed = None
            if declared is not None and declared is not True and declared != expected:
                if not root or declared < cursor or declared % member_alignment:
                    raise _Mismatch(f"{where} has Offset {declared}, not {expected}")
                offset = placed = declared
            explicit.append(placed)
            cursor = offset + size
            alignment = max(alignment, member_alignment)
        alignment = self.aggregate(alignment)
        return _align_to(cursor, alignment), alignment, tuple(explicit)


class _Scalar(_Std430):
    """GL_EXT_scalar_block_layout: every type is aligned as its scalar."""

    def vector(self, scalar_size, count):
        return scalar_size * count, scalar_size


class _Std140(_Std430):
    """GLSL 4.60 section 7.6.2.2: arrays, matrices and structures are aligned to 16 bytes."""

    def aggregate(self, alignment):
        return _align_to(alignment, 16)


_DEVICE_LAYOUTS = {"std430": _Std430, "scalar": _Scalar, "std140": _Std140}


def device_block_layout(
    layout, struct_id, types, decorations, member_decorations, array_length
):
    """The explicit offset of each member of a block in device memory under ``layout`` (``None`` where it follows).

    Raises ``ValueError`` when the layout does not reproduce the decorations or cannot size a member.
    """
    module = _DEVICE_LAYOUTS[layout](
        types, decorations, member_decorations, array_length
    )
    return module.struct(struct_id, "", root=True)[2]


def storage_block_placement(
    block, struct_id, types, decorations, member_decorations, array_length
):
    """The layout of a storage block that is not std430, or ``None``, and the offset of each member it does not place.

    The offsets are ``None`` where the layout places all members; a type these rules do not size leaves both ``None``.
    ``array_length(length_id)`` returns the integer value of an array length operand, or ``None``.
    """
    mismatch = None
    for layout, rules in _DEVICE_LAYOUTS.items():
        module = rules(types, decorations, member_decorations, array_length)
        try:
            _size, _alignment, offsets = module.struct(struct_id, "", root=True)
        except _Unsized:
            return None, None
        except _Mismatch as error:
            mismatch = mismatch or error
            continue
        if not any(offset is not None for offset in offsets):
            offsets = None
        return None if layout == "std430" else layout, offsets
    raise SpirvBlockLayoutUnsupportedError(
        block,
        f"is a storage block whose layout is not std430 ({mismatch}), scalar or std140; CrossGL storage buffers have "
        "no declaration that reproduces it",
    )
