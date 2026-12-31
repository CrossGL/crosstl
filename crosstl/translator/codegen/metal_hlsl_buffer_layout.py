"""Metal declarations that reproduce HLSL constant and structured buffer layouts.

Metal aligns vectors to their full size, stores ``bool`` in one byte and pads
arrays of scalars to the scalar size, so a struct copied from HLSL does not
match the bytes the host writes. For every constant buffer and struct that an
HLSL buffer reaches, this planner emits a Metal struct whose members sit at the
exact HLSL offsets:

* explicit ``char`` padding moves a member to its HLSL offset;
* vectors use ``packed_*`` storage, which has scalar alignment;
* ``bool`` uses four-byte ``uint`` storage; reads convert back to ``bool``;
* constant-buffer arrays of scalars or vectors use four-component storage so
  each element occupies one 16-byte register; element reads select the
  original components. The last element of an HLSL array is not padded, so
  when the next member packs into its register the array is stored as its
  register words instead, ``struct { T v[...]; }`` with none after the last
  element, and an element helper reads ``v[4 * i]`` onwards;
* constant-buffer matrices keep the native type when its columns match the
  HLSL registers (``floatCx4``). Every other float, integer or boolean matrix
  is stored as its register words, ``struct { T v[...]; }`` with four words
  per register and none after the last vector, so the next member may pack
  into that register as in HLSL; a load helper builds the matrix on reads and
  a store helper splits it on writes;
* a ``row_major`` matrix holds one row per register. When its rows have four
  float components they are the columns of a native ``floatRx4``, which is
  read through ``transpose``; other shapes use register words whose load
  helper reads the rows;
* members with ``packoffset`` sit at the bytes it names, in offset order.

GLSL uniform blocks marked ``@ buffer_layout(std140)`` are planned the same way
at their std140 offsets (:mod:`std140_buffer_layout`). Their arrays and
matrices pad every element and column to 16 bytes, so a ``floatCx3`` matrix
keeps its native type too, and a nested struct ends with explicit padding up
to its std140 size, which is its array stride.

A layout that Metal cannot express raises :class:`HlslLayoutError` instead of
silently reading other bytes.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .array_utils import fold_array_type_counts, split_outer_array_dimension
from .glsl_block_layout import (
    GLSL_BLOCK_LAYOUTS,
    SCALAR_BLOCK_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
    block_matrix_vector_stride,
    block_size,
    layout_array_stride,
    layout_struct_placements,
)
from .hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
    HlslMemberPlacement,
    align_to,
    array_type,
    oriented_matrix_type,
    scalar_type,
    struct_type,
    vector_type,
)

# Layouts whose arrays put every element in its own 16-byte register and whose
# matrices put every column (or row) in one.
REGISTER_LAYOUTS = (HLSL_CBUFFER_LAYOUT, STD140_LAYOUT)
LAYOUT_LABELS = {
    HLSL_CBUFFER_LAYOUT: "HLSL",
    HLSL_STRUCTURED_LAYOUT: "HLSL",
    STD140_LAYOUT: "std140",
    STD430_LAYOUT: "std430",
    SCALAR_BLOCK_LAYOUT: "scalar",
}

METAL_SCALAR_STORAGE = {
    "bool": ("uint", 4),
    "int": ("int", 4),
    "uint": ("uint", 4),
    "float": ("float", 4),
    "double": ("double", 8),
    "long": ("long", 8),
    "ulong": ("ulong", 8),
    "float16": ("half", 2),
    "bfloat16": ("bfloat", 2),
    "int16": ("short", 2),
    "uint16": ("ushort", 2),
    "int8": ("char", 1),
    "uint8": ("uchar", 1),
}

_VECTOR_SCALAR_SIZES = {name: size for name, size in METAL_SCALAR_STORAGE.values()}

METAL_ELEMENT_SUFFIXES = {1: ".x", 2: ".xy", 3: ".xyz", 4: ""}

# The Metal type map spells 64-bit integer scalars with their fixed-width
# names; the layout tables use the Metal ``long``/``ulong`` keywords, which
# name the same types.
METAL_SCALAR_ALIASES = {
    "int64_t": "long",
    "uint64_t": "ulong",
    "bfloat": "bfloat16",
    "bfloat16": "bfloat16",
}
# The layout tables' names of Metal's 8- and 16-bit scalars.
METAL_NARROW_SCALARS = {
    "half": "float16",
    "bfloat": "bfloat16",
    "short": "int16",
    "ushort": "uint16",
    "char": "int8",
    "uchar": "uint8",
}
# The type a scalar member is declared with. 64-bit integers take their
# fixed-width names, as the rest of the Metal output spells them.
METAL_SCALAR_MEMBER_TYPES = {
    "bool": "uint",
    "int": "int",
    "uint": "uint",
    "float": "float",
    "double": "double",
    "long": "int64_t",
    "ulong": "uint64_t",
    "float16": "half",
    "bfloat16": "bfloat",
    "int16": "short",
    "uint16": "ushort",
    "int8": "char",
    "uint8": "uchar",
}
# The references that a helper takes and returns.
_REFERENCES = (
    "constant",
    "thread",
    "const thread",
    "threadgroup",
    "const threadgroup",
    "device",
    "const device",
)
# The types that values of the stored types above have in expressions: Metal output computes with 32-bit integers.
_COMPUTED = {"short": "int", "ushort": "uint", "char": "int", "uchar": "uint"}


def _value_type(storage):
    """The type that a scalar stored as ``storage`` has in expressions."""
    return _COMPUTED[storage] if storage in _COMPUTED else storage


def _computed(storage, width):
    """The conversion that reads ``width`` components stored as ``storage``, or ``None`` when they stay as they are."""
    if storage not in _COMPUTED:
        return None
    return _COMPUTED[storage] + ("" if width == 1 else str(width))


@dataclass
class MetalLayoutMember:
    """One member of a Metal struct that reproduces an HLSL layout."""

    name: str
    offset: int
    storage_type: str
    array_count: Optional[int] = None
    size: int = 0
    alignment: int = 1
    # Conversion applied when the member (or, for arrays, an element) is read.
    read_conversion: Optional[str] = None
    # Conversion applied to a logical value before it is stored.
    write_conversion: Optional[str] = None
    # Components selected after indexing an array whose elements were widened.
    element_suffix: str = ""
    nested_struct: Optional[str] = None
    # Helper that reads element ``i`` of an array held as register words: ``helper(storage, i)``.
    element_load: Optional[str] = None
    # Extents after the first of an array of arrays, outermost first. Storage, conversions and suffix describe
    # the innermost element, which takes ``1 + len(inner_counts)`` subscripts; an ``element_load`` helper takes
    # the row-major flattened index of those subscripts.
    inner_counts: Tuple[int, ...] = ()

    @property
    def dimensions(self):
        """Subscripts that select one element of an array member, ``0`` for other members."""
        if self.array_count is None and not self.element_load:
            return 0
        return 1 + len(self.inner_counts)

    @property
    def converted(self):
        return bool(
            self.read_conversion
            or self.write_conversion
            or self.element_suffix
            or self.element_load
            or self.storage_type.startswith("packed_")
        )


@dataclass
class MetalLayoutPlan:
    """A Metal struct definition that matches one HLSL layout."""

    name: str
    layout: str
    members: List[MetalLayoutMember] = field(default_factory=list)
    padding: Dict[str, int] = field(default_factory=dict)
    size: int = 0
    alignment: int = 1
    # Bytes after the last member that belong to the struct (std140 rounds a
    # struct's size up to its alignment).
    tail_padding: int = 0

    def member(self, name):
        for member in self.members:
            if member.name == name:
                return member
        return None

    def declaration_lines(self, padding_name):
        lines = []
        for index, member in enumerate(self.members):
            padding = self.padding.get(member.name, 0)
            if padding:
                lines.append(f"char {padding_name(index)}[{padding}];")
            suffix = f"[{member.array_count}]" if member.array_count is not None else ""
            if member.array_count is not None:
                suffix += "".join(f"[{count}]" for count in member.inner_counts)
            lines.append(f"{member.storage_type} {member.name}{suffix};")
        if self.tail_padding:
            lines.append(
                f"char {padding_name(len(self.members))}[{self.tail_padding}];"
            )
        return lines


def same_storage(first, second):
    """Whether two :class:`MetalLayoutPlan` of one structure declare the same members at the same offsets."""
    return [_placed_storage(member) for member in first.members] == [
        _placed_storage(member) for member in second.members
    ]


def _placed_storage(member):
    return (
        member.name,
        member.offset,
        member.storage_type,
        member.array_count,
        member.inner_counts,
        member.element_suffix,
    )


class MetalHlslBufferLayouts:
    """Plan Metal storage for the HLSL buffers of one program."""

    def __init__(self, type_resolver, int_constants=None):
        # ``type_resolver(type_name)`` returns ``("struct", name, members)`` for a
        # struct, where members are ``(member_name, raw_type)`` pairs, or the
        # Metal spelling of a value type.
        self.type_resolver = type_resolver
        # Named integer constants that array counts such as ``float4[N * 3]`` use.
        self.int_constants: Dict[str, int] = dict(int_constants or {})
        self.struct_plans: Dict[str, MetalLayoutPlan] = {}
        self.struct_layouts: Dict[str, str] = {}
        # Definitions of the register-word storage structs of matrices and
        # trimmed arrays, with their helpers, by struct name.
        self.matrix_storages: Dict[str, str] = {}
        # ``(vector_words, row_major, scalar)`` of each matrix those structs hold, by struct name.
        self.matrix_word_layouts: Dict[str, Tuple[int, bool, str]] = {}
        # ``(word, width, step)`` of each trimmed array: element ``i`` is ``width`` words from ``step * i``.
        self.trimmed_arrays: Dict[str, Tuple[str, int, int]] = {}
        # The matrix storage that the helper of each trimmed array of matrices refers to.
        self.trimmed_matrices: Dict[str, str] = {}
        # Definitions of the storage of structure and matrix arrays whose elements end before their last register does.
        self.element_storages: Dict[str, str] = {}
        # Structures whose last register another member shares, which Metal's alignment of 16 bytes would keep free.
        self.shared_tails: Set[str] = set()
        self.in_shared_tail = False

    def add_matrix_storage(
        self, name, scalar, columns, rows, words, row_major, vector_words=4
    ):
        """Define the register-word struct ``name`` of one matrix shape once."""
        if name not in self.matrix_storages:
            self.matrix_storages[name] = metal_matrix_storage_definition(
                name, scalar, columns, rows, words, row_major, vector_words
            )
            self.matrix_word_layouts[name] = (vector_words, row_major, scalar)

    def has_gaps(self, plan):
        """Whether the declared members of ``plan`` are not the ones that a list of the structure's values gives."""
        return bool(plan.padding) or any(
            member.element_suffix
            or member.element_load
            or member.storage_type in self.matrix_storages
            or (member.write_conversion or "").startswith("uint")
            for member in plan.members
        )

    def matrix_element_word(self, name, column, row):
        """``(index, write_conversion)`` of the word holding element ``[column][row]`` of matrix storage ``name``.

        ``column`` and ``row`` are Metal expressions. The word is the element itself, so a store or an update
        of one element writes it in place, as the storage's ``_store`` helper would place it.
        """
        layout = self.matrix_word_layouts.get(name)
        if layout is None:
            return None
        vector_words, row_major, scalar = layout
        major, minor = (row, column) if row_major else (column, row)
        if re.fullmatch(r"\d+[uU]?", major) and re.fullmatch(r"\d+[uU]?", minor):
            index = str(
                vector_words * int(major.rstrip("uU")) + int(minor.rstrip("uU"))
            )
        else:
            index = f"{vector_words} * ({major}) + ({minor})"
        return index, "uint" if scalar == "bool" else None

    def storage_definitions(self, plan):
        """Definitions of the storage that the matrices and arrays of ``plan`` use.

        Each definition has an include guard, so every struct that needs one
        may emit it.
        """
        definitions = {**self.matrix_storages, **self.element_storages}
        names = dict.fromkeys(member.storage_type for member in plan.members)
        return "".join(definitions[name] for name in names if name in definitions)

    # Type descriptions -------------------------------------------------
    def layout_type(self, raw_type, stack=(), row_major=False):
        """The layout type of ``raw_type``; ``row_major`` orients a matrix (or the matrices of an array)."""
        raw_type = fold_array_type_counts(str(raw_type).strip(), self.int_constants)
        array_parts = split_outer_array_dimension(raw_type)
        if array_parts is not None and array_parts[1].isdigit():
            element = self.layout_type(array_parts[0], stack, row_major)
            return array_type(element, int(array_parts[1]))
        if raw_type.endswith("[]"):
            raise HlslLayoutError("unsized arrays in HLSL buffers are not supported")

        resolved = self.type_resolver(raw_type)
        if isinstance(resolved, tuple) and resolved and resolved[0] == "struct":
            _kind, name, members = resolved
            if name in stack:
                raise HlslLayoutError(f"recursive struct '{name}' in an HLSL buffer")
            # Members are ``(name, raw_type[, row_major[, offset, alignment]])``; ``offset`` and ``alignment``
            # come from the member's ``@offset`` and ``@align``.
            return struct_type(
                name,
                [
                    (
                        member[0],
                        self.layout_type(
                            member[1], (*stack, name), len(member) > 2 and member[2]
                        ),
                    )
                    for member in members
                ],
                [member[3] if len(member) > 3 else None for member in members],
                [member[4] if len(member) > 4 else None for member in members],
            )

        metal_type = str(resolved)
        if metal_type in METAL_SCALAR_ALIASES:
            return scalar_type(METAL_SCALAR_ALIASES[metal_type])
        scalar_match = re.fullmatch(
            r"(bool|int|uint|float|double|long|ulong|half|bfloat|short|ushort|char|uchar)([234])?",
            metal_type,
        )
        if scalar_match is not None:
            scalar, width = scalar_match.groups()
            if scalar in METAL_NARROW_SCALARS:
                scalar = METAL_NARROW_SCALARS[scalar]
            if width is None:
                return scalar_type(scalar)
            return vector_type(scalar, int(width))
        # Metal ``floatCxR`` and ``crosstl_intCxR`` hold C column vectors of R
        # components, which are the in-memory vectors of the HLSL matrix.
        matrix_match = re.fullmatch(
            r"(?:crosstl_)?(float|double|int|uint|bool)([234])x([234])", metal_type
        )
        if matrix_match is not None and (
            metal_type.startswith("crosstl_")
            == (matrix_match.group(1) in ("int", "uint", "bool"))
        ):
            scalar, columns, rows = matrix_match.groups()
            return oriented_matrix_type(scalar, int(columns), int(rows), row_major)
        raise HlslLayoutError(f"type '{raw_type}' has no HLSL buffer layout")

    # Struct plans -------------------------------------------------------
    def find_shared_tails(self, layout_type, root=True):
        """Note the structures in the constant buffer ``layout_type`` whose last register the member after them shares.

        A structure keeps one Metal declaration, so this comes before the first plan.
        """
        placements, _size = layout_struct_placements(
            layout_type, HLSL_CBUFFER_LAYOUT, root
        )
        placements = sorted(placements, key=lambda placement: placement.offset)
        for index, placement in enumerate(placements):
            struct = _innermost(placement.layout_type)
            if struct.kind != "struct":
                continue
            end = align_to(placement.offset + placement.size, 16)
            if index + 1 < len(placements) and placements[index + 1].offset < end:
                self._share_tail(struct)
            self.find_shared_tails(struct, root=False)

    def _share_tail(self, layout_type):
        """Give ``layout_type`` and the structures in it no member that Metal aligns to 16 bytes."""
        if layout_type.kind == "struct":
            self.shared_tails.add(layout_type.struct_name)
            for member in layout_type.members:
                self._share_tail(_innermost(member[1]))

    def require_struct(self, layout_type, layout):
        """Plan the struct ``layout_type`` for ``layout`` (and nested structs)."""
        name = layout_type.struct_name
        existing = self.struct_layouts.get(name)
        if existing is not None and existing != layout:
            existing_plan = self.struct_plans[name]
            candidate = self.plan_members(name, layout_type, layout)
            if not same_storage(existing_plan, candidate):
                raise HlslLayoutError(
                    f"struct '{name}' is used in HLSL constant and structured "
                    "buffers with different layouts"
                )
            return existing_plan
        if existing is not None:
            return self.struct_plans[name]
        self.struct_layouts[name] = layout
        plan = self.plan_members(name, layout_type, layout)
        self.struct_plans[name] = plan
        return plan

    def plan_members(self, name, layout_type, layout, root=False):
        outer = self.in_shared_tail
        self.in_shared_tail = (
            layout == HLSL_CBUFFER_LAYOUT and not root and name in self.shared_tails
        )
        try:
            return self._plan_members(name, layout_type, layout, root)
        finally:
            self.in_shared_tail = outer

    def _plan_members(self, name, layout_type, layout, root):
        placements, _source_size = layout_struct_placements(layout_type, layout, root)
        label = LAYOUT_LABELS[layout]
        # Metal lays a struct out in member order; members placed by packoffset
        # are declared in the order of their offsets.
        placements = sorted(placements, key=lambda placement: placement.offset)
        plan = MetalLayoutPlan(name=name, layout=layout)
        cursor = 0
        max_alignment = 1
        for index, placement in enumerate(placements):
            following = (
                placements[index + 1].offset if index + 1 < len(placements) else None
            )
            member = self.member_storage(placement, layout, following)
            if member.offset % member.alignment:
                raise HlslLayoutError(
                    f"member '{placement.name}' of '{name}' at {label} offset "
                    f"{member.offset} cannot use Metal storage '{member.storage_type}'"
                )
            if member.offset < cursor:
                raise HlslLayoutError(
                    f"member '{placement.name}' of '{name}' at {label} offset "
                    f"{member.offset} overlaps the Metal storage of the previous member"
                )
            if member.offset > cursor:
                plan.padding[member.name] = member.offset - cursor
            plan.members.append(member)
            cursor = member.offset + member.size
            max_alignment = max(max_alignment, member.alignment)
        if layout in GLSL_BLOCK_LAYOUTS and not root:
            # The struct's size is where the next member may start (and, but for
            # the scalar layout, its array stride); it is a multiple of the
            # struct's alignment, which no Metal member alignment exceeds.
            source_size = block_size(layout_type, layout)
            if source_size < cursor:
                raise HlslLayoutError(
                    f"struct '{name}' needs {cursor} bytes of Metal storage but has a "
                    f"{label} size of {source_size}"
                )
            plan.tail_padding = source_size - cursor
            cursor = source_size
        plan.alignment = max_alignment
        plan.size = align_to(cursor, max_alignment)
        # std140 and std430 align every vector at least as Metal does, so a
        # natural vector type never moves a member or changes a struct's size.
        self.use_natural_vector_storage(
            plan, cursor, root or layout in (STD140_LAYOUT, STD430_LAYOUT)
        )
        return plan

    @staticmethod
    def use_natural_vector_storage(plan, end, root):
        """Replace ``packed_*`` two- and four-component vectors by natural types.

        Those vectors have the same size either way, so a naturally aligned
        offset keeps every member, and the explicit padding before it, in place.
        A nested struct keeps its alignment, which determines its offset and
        array stride in the enclosing layout; the root of a constant buffer may
        raise its alignment while its size stays the same.
        """
        for member in plan.members:
            match = re.fullmatch(r"packed_([a-z]+)([24])", member.storage_type)
            if match is None:
                continue
            scalar, width = match.group(1), int(match.group(2))
            scalar_size = _VECTOR_SCALAR_SIZES.get(scalar, 4)
            alignment = scalar_size * width
            if member.offset % alignment:
                continue
            if alignment > plan.alignment and (
                not root or align_to(end, alignment) != plan.size
            ):
                continue
            member.storage_type = f"{scalar}{width}"
            if member.read_conversion == member.storage_type:
                member.read_conversion = None
            member.alignment = alignment
            plan.alignment = max(plan.alignment, alignment)

    def member_storage(self, placement, layout, following=None):
        """Metal storage of one member; ``following`` is the offset of the member after it, if any."""
        layout_type = placement.layout_type
        offset = placement.offset
        if layout_type.kind == "array":
            return self.array_member_storage(placement, layout, following)
        storage_type, size, alignment, read, write, nested = self.value_storage(
            layout_type, layout
        )
        return MetalLayoutMember(
            name=placement.name,
            offset=offset,
            storage_type=storage_type,
            size=size,
            alignment=alignment,
            read_conversion=read,
            write_conversion=write,
            nested_struct=nested,
        )

    def value_storage(self, layout_type, layout):
        """``(type, size, alignment, read, write, nested_struct)`` for one value."""
        kind = layout_type.kind
        if kind == "scalar":
            _, size = METAL_SCALAR_STORAGE[layout_type.scalar]
            storage = METAL_SCALAR_MEMBER_TYPES[layout_type.scalar]
            read = "bool" if layout_type.scalar == "bool" else _COMPUTED.get(storage)
            write = storage if storage in _COMPUTED else None
            return storage, size, size, read, write, None
        if kind == "vector":
            storage, size = METAL_SCALAR_STORAGE[layout_type.scalar]
            width = layout_type.components
            # A packed vector converts to its natural type when read: matrix
            # products and the vector built-ins take no packed operands.
            read = f"{_value_type(storage)}{width}"
            write = f"{storage}{width}" if storage in _COMPUTED else None
            if layout_type.scalar == "bool":
                read = f"bool{width}"
                write = f"uint{width}"
            return f"packed_{storage}{width}", size * width, size, read, write, None
        if kind == "matrix":
            if layout in (STD430_LAYOUT, SCALAR_BLOCK_LAYOUT):
                return self.block_matrix_storage(layout_type, layout)
            if layout == HLSL_STRUCTURED_LAYOUT:
                return self.structured_matrix_storage(layout_type)
            if layout not in REGISTER_LAYOUTS:
                raise HlslLayoutError(
                    f"{LAYOUT_LABELS[layout]} matrices have no Metal layout"
                )
            # A std140 matrix is an array of its columns (rows): the last one is
            # padded like the others.
            return self.matrix_storage(
                layout_type, padded=layout == STD140_LAYOUT, layout=layout
            )
        if kind == "struct":
            plan = self.require_struct(layout_type, layout)
            return plan.name, plan.size, plan.alignment, None, None, plan.name
        raise HlslLayoutError(f"unsupported HLSL buffer value kind '{kind}'")

    def array_member_storage(self, placement, layout, following=None):
        layout_type = placement.layout_type
        element = layout_type.element
        count = layout_type.count
        label = LAYOUT_LABELS[layout]
        if element.kind == "array":
            return self.nested_array_member_storage(placement, layout, following)
        if layout in REGISTER_LAYOUTS and element.kind in ("scalar", "vector"):
            storage, size = METAL_SCALAR_STORAGE[element.scalar]
            width = element.components if element.kind == "vector" else 1
            if size == 8 and element.scalar == "double":
                raise HlslLayoutError(
                    f"arrays of doubles in {label} buffers are not supported"
                )
            stride = 32 if size * width > 16 else 16
            # Metal aligns ``long4`` to 32 bytes, and HLSL each element to a register of 16.
            if layout == HLSL_CBUFFER_LAYOUT and (
                size * width > 16
                or self.shares_last_register(placement, stride * count, following)
            ):
                return self.trimmed_array_storage(placement, element.scalar, width)
            if size == 8:
                return self.wide_array_storage(placement, storage, width)
            if size < 4:
                # A 16-byte slot holds eight or sixteen narrow components, and Metal's vectors have four at most.
                return MetalLayoutMember(
                    name=placement.name,
                    offset=placement.offset,
                    storage_type=f"array<{storage}4, {4 // size}>",
                    array_count=count,
                    size=16 * count,
                    alignment=4 * size,
                    read_conversion=_computed(storage, width),
                    element_suffix=f"[0]{METAL_ELEMENT_SUFFIXES[width]}",
                )
            read = write = None
            if element.scalar == "bool":
                read = "bool" if width == 1 else f"bool{width}"
                write = "uint" if width == 1 else f"uint{width}"
            return MetalLayoutMember(
                name=placement.name,
                offset=placement.offset,
                storage_type=f"{storage}4",
                array_count=count,
                size=16 * count,
                alignment=16,
                read_conversion=read,
                write_conversion=write,
                element_suffix=METAL_ELEMENT_SUFFIXES[width],
            )
        if layout in REGISTER_LAYOUTS and element.kind == "matrix":
            stride = 16 * element.registers
            if layout == HLSL_CBUFFER_LAYOUT and self.shares_last_register(
                placement, stride * count, following
            ):
                return self.trimmed_matrix_array_storage(placement, element, stride)
            storage = self.matrix_storage(element, padded=True, layout=layout)
        elif layout in (STD430_LAYOUT, SCALAR_BLOCK_LAYOUT) and element.kind in (
            "scalar",
            "vector",
        ):
            storage = self.block_array_element_storage(layout_type, layout)
        else:
            storage = self.value_storage(element, layout)
        storage_type, size, alignment, read, write, nested = storage
        if layout in REGISTER_LAYOUTS or layout in GLSL_BLOCK_LAYOUTS:
            stride = layout_array_stride(layout_type, layout)
            if (
                size < stride
                and layout == HLSL_CBUFFER_LAYOUT
                and element.kind == "struct"
            ):
                return self.struct_array_storage(
                    placement, nested, size, alignment, stride, following
                )
            if size != stride:
                raise HlslLayoutError(
                    f"array '{placement.name}' has a {stride}-byte {label} element "
                    f"stride but Metal element storage of {size} bytes"
                )
        return MetalLayoutMember(
            name=placement.name,
            offset=placement.offset,
            storage_type=storage_type,
            array_count=count,
            size=size * count,
            alignment=alignment,
            read_conversion=read,
            write_conversion=write,
            nested_struct=nested,
        )

    def shares_last_register(self, placement, size, following):
        """Whether another member may start before the ``size`` bytes of a constant-buffer array end."""
        return self.in_shared_tail or (
            following is not None and following < placement.offset + size
        )

    @staticmethod
    def wide_array_storage(placement, storage, width):
        """Storage of a std140 or constant-buffer array of 64-bit integer scalars or vectors.

        std140 rounds the stride of every array up to a ``vec4``'s 16 bytes, so a 64-bit scalar or two-component
        element takes 16 bytes and a three- or four-component one 32, aligned alike (GLSL 4.60 section 7.6.2.2,
        rules 1 to 4). HLSL's registers give the same. ``long2`` and ``long4`` have exactly those sizes and alignments in Metal (MSL 3.2 table 2.4),
        and a read selects the element's components.
        """
        lanes = 2 if width <= 2 else 4
        stride = 8 * lanes
        count = placement.layout_type.count
        return MetalLayoutMember(
            name=placement.name,
            offset=placement.offset,
            storage_type=f"{storage}{lanes}",
            array_count=count,
            size=stride * count,
            alignment=stride,
            element_suffix={1: ".x", 3: ".xyz"}.get(width, ""),
        )

    def nested_array_member_storage(self, placement, layout, following):
        """Storage of an array of arrays, planned as the one-dimensional array of its innermost elements.

        Each of these layouts places an array of arrays as the arrays it contains, one after another: the stride of
        a dimension is the size of its element rounded up to the array alignment (GLSL 4.60 section 7.6.2.2, rules
        4 and 10, applied per dimension; HLSL starts each element of a constant-buffer array in a new register).
        That makes every outer stride the inner extent times the inner stride, as Metal's nested C arrays have it,
        which is checked here for each dimension of the layouts that define their own strides.
        """
        counts = []
        level = placement.layout_type
        while level.kind == "array":
            counts.append(level.count)
            level = level.element
        total = 1
        for count in counts:
            total *= count
        flat_type = array_type(level, total)
        flat = HlslMemberPlacement(
            placement.name, flat_type, placement.offset, placement.size
        )
        member = self.array_member_storage(flat, layout, following)
        # HLSL structured buffers pack arrays as C does, which Metal's arrays reproduce.
        checked = layout in REGISTER_LAYOUTS or layout in GLSL_BLOCK_LAYOUTS
        element_stride = layout_array_stride(flat_type, layout) if checked else 0
        level, inner = placement.layout_type, total
        while checked and level.kind == "array":
            inner //= level.count
            stride = layout_array_stride(level, layout)
            if stride != inner * element_stride:
                raise HlslLayoutError(
                    f"array '{placement.name}' has a {stride}-byte {LAYOUT_LABELS[layout]} stride in a dimension "
                    f"whose Metal storage takes {inner * element_stride} bytes per element"
                )
            level = level.element
        if not member.element_load:
            member.array_count = counts[0]
        member.inner_counts = tuple(counts[1:])
        return member

    def trimmed_array_storage(self, placement, scalar, width):
        """Register words of a constant-buffer array whose last register the next member shares.

        Element ``i`` starts at byte ``16 * i`` and the storage ends after the
        last element's ``width`` words, where HLSL packs the next member.
        """
        count = placement.layout_type.count
        word, size = METAL_SCALAR_STORAGE[scalar]
        logical = word if scalar in METAL_NARROW_SCALARS.values() else scalar
        logical += "" if width == 1 else str(width)
        name = f"crosstl_hlsl_cbuffer_{logical}_array{count}"
        step = (32 if size * width > 16 else 16) // size
        words = step * (count - 1) + width
        if name not in self.matrix_storages:
            self.matrix_storages[name] = metal_trimmed_array_storage_definition(
                name, scalar, width, words, step
            )
            self.trimmed_arrays[name] = (word, width, step)
        return MetalLayoutMember(
            name=placement.name,
            offset=placement.offset,
            storage_type=name,
            size=size * words,
            alignment=size,
            element_load=f"{name}_element",
        )

    def trimmed_matrix_array_storage(self, placement, element, stride):
        """Register words of a constant-buffer array of matrices whose last register the next member shares."""
        count = placement.layout_type.count
        matrix, size, alignment, read, write, _nested = self.matrix_storage(
            element, padded=False
        )
        name = f"{matrix}_array{count}"
        size += stride * (count - 1)
        self.trimmed_matrices[name] = matrix
        self.element_storages[name] = self.matrix_storages[matrix] + metal_guarded(
            name,
            f"struct {name} {{\n    {METAL_SCALAR_STORAGE[element.scalar][0]} v[{size // 4}];\n}};\n"
            + _reference_helpers(
                name,
                matrix,
                f"reinterpret_cast<SPACE {matrix}&>(a.v[{stride // 4} * index])",
            ),
        )
        return MetalLayoutMember(
            name=placement.name,
            offset=placement.offset,
            storage_type=name,
            size=size,
            alignment=alignment,
            read_conversion=read,
            write_conversion=write,
            element_load=f"{name}_at",
        )

    def struct_array_storage(
        self, placement, struct, size, alignment, stride, following
    ):
        """Storage of a constant-buffer array of ``struct``, which takes ``size`` bytes of a ``stride``-byte element.

        HLSL doesn't pad the last element, so the member after the array may start in its last register. Such an array
        ends with the bare structure, and a helper refers to its elements.
        """
        count = placement.layout_type.count
        element = f"crosstl_hlsl_cbuffer_{struct}_element"
        definition = metal_guarded(
            element,
            f"struct {element} {{\n    {struct} value;\n    char padding[{stride - size}];\n}};\n",
        )
        if not self.shares_last_register(placement, stride * count, following):
            self.element_storages[element] = definition
            return MetalLayoutMember(
                name=placement.name,
                offset=placement.offset,
                storage_type=element,
                array_count=count,
                size=stride * count,
                alignment=alignment,
                element_suffix=".value",
                nested_struct=struct,
            )
        name = f"crosstl_hlsl_cbuffer_{struct}_array{count}"
        first = f"    {element} first[{count - 1}];\n" if count > 1 else ""
        self.element_storages[name] = definition + metal_guarded(
            name,
            f"struct {name} {{\n{first}    {struct} last;\n}};\n"
            + _reference_helpers(
                name, struct, f"reinterpret_cast<SPACE {element}*>(&a)[index].value"
            ),
        )
        return MetalLayoutMember(
            name=placement.name,
            offset=placement.offset,
            storage_type=name,
            size=stride * (count - 1) + size,
            alignment=alignment,
            element_load=f"{name}_at",
            nested_struct=struct,
        )

    def matrix_storage(self, layout_type, padded, layout=HLSL_CBUFFER_LAYOUT):
        """Storage of a constant-buffer matrix, as returned by :meth:`value_storage`.

        ``padded`` storage fills the last register too, as array elements do.
        """
        scalar = layout_type.scalar
        registers, components = layout_type.registers, layout_type.components
        row_major = layout_type.row_major
        columns, rows = (
            (components, registers) if row_major else (registers, components)
        )
        if scalar == "double":
            raise HlslLayoutError("Metal has no double-precision matrices")
        if scalar == "float" and components == 4 and not self.in_shared_tail:
            # Each register holds a whole float4: a column, or a row of the transpose.
            native = f"float{registers}x4"
            conversion = "transpose" if row_major else None
            return native, 16 * registers, 16, conversion, conversion, None
        if scalar == "float" and components == 3 and layout == STD140_LAYOUT:
            # Metal's float3 columns take 16 bytes, as std140 columns (rows) do.
            native = f"float{registers}x3"
            conversion = "transpose" if row_major else None
            return native, 16 * registers, 16, conversion, conversion, None
        name = f"crosstl_hlsl_cbuffer_{scalar}{columns}x{rows}"
        if row_major:
            name += "_row_major"
        if padded:
            name += "_padded"
        words = 4 * registers if padded else 4 * (registers - 1) + components
        self.add_matrix_storage(name, scalar, columns, rows, words, row_major)
        return name, 4 * words, 4, f"{name}_load", f"{name}_store", None

    def block_array_element_storage(self, layout_type, layout):
        """Storage of one element of a std430 or scalar array of scalars or vectors.

        The elements are packed, so the stride is the element size, except for
        the three-component vectors of std430, whose stride of four components
        is that of Metal's natural ``float3``.
        """
        element = layout_type.element
        storage = self.value_storage(element, layout)
        stride = layout_array_stride(layout_type, layout)
        if storage[1] == stride:
            return storage
        if element.kind == "vector" and element.components == 3:
            scalar, size = METAL_SCALAR_STORAGE[element.scalar]
            if 4 * size == stride and size <= 4:
                read = "bool3" if element.scalar == "bool" else _computed(scalar, 3)
                write = "uint3" if element.scalar == "bool" else None
                if size < 4 and read is not None:
                    write = f"{scalar}3"
                return f"{scalar}3", stride, stride, read, write, None
        raise HlslLayoutError(
            f"{LAYOUT_LABELS[layout]} arrays of {element.scalar} values with a "
            f"{stride}-byte stride have no Metal layout"
        )

    def block_matrix_storage(self, layout_type, layout):
        """Storage of a std430 or scalar matrix, as returned by :meth:`value_storage`.

        A std430 float matrix stores its columns (rows, for ``row_major``) at
        the stride of Metal's native matrix of that column type; the scalar
        layout packs them, so its words are loaded and stored by helpers.
        """
        scalar = layout_type.scalar
        if scalar != "float":
            raise HlslLayoutError(f"Metal has no {scalar} matrices")
        registers, components = layout_type.registers, layout_type.components
        row_major = layout_type.row_major
        stride = block_matrix_vector_stride(layout_type, layout)
        if layout == STD430_LAYOUT:
            native = f"float{registers}x{components}"
            alignment = 8 if components == 2 else 16
            if stride != alignment:
                raise HlslLayoutError(
                    f"a {stride}-byte std430 matrix stride has no Metal layout"
                )
            conversion = "transpose" if row_major else None
            return native, stride * registers, alignment, conversion, conversion, None
        columns, rows = (
            (components, registers) if row_major else (registers, components)
        )
        name = f"crosstl_scalar_{scalar}{columns}x{rows}"
        if row_major:
            name += "_row_major"
        words = components * registers
        self.add_matrix_storage(
            name, scalar, columns, rows, words, row_major, vector_words=components
        )
        return name, 4 * words, 4, f"{name}_load", f"{name}_store", None

    def structured_matrix_storage(self, layout_type):
        """Storage of a structured-buffer matrix, as returned by :meth:`value_storage`.

        A structured buffer packs a matrix's columns (rows, for ``row_major``)
        one after another at four-byte alignment, so ``float3x3`` takes 36
        bytes. Metal's matrices align their columns to 8 or 16 bytes, so the
        matrix is held as its words and read and written through helpers.
        """
        scalar = layout_type.scalar
        if scalar not in ("float", "int", "uint", "bool"):
            raise HlslLayoutError(f"Metal has no {scalar} matrices")
        registers, components = layout_type.registers, layout_type.components
        row_major = layout_type.row_major
        columns, rows = (
            (components, registers) if row_major else (registers, components)
        )
        name = f"crosstl_hlsl_structured_{scalar}{columns}x{rows}"
        if row_major:
            name += "_row_major"
        words = components * registers
        self.add_matrix_storage(
            name, scalar, columns, rows, words, row_major, vector_words=components
        )
        return name, 4 * words, 4, f"{name}_load", f"{name}_store", None

    def plan_cbuffer(self, name, members, layout=HLSL_CBUFFER_LAYOUT):
        """Plan a constant buffer declared with HLSL packing or as a GLSL std140, std430 or scalar block.

        ``members`` are ``(name, raw_type, row_major, offset[, alignment])``,
        where ``offset`` is the byte offset of a ``packoffset`` or ``offset``
        qualifier and ``alignment`` that of an ``align`` qualifier, or ``None``.
        """
        return self.plan_members(
            name, self.block_layout_type(name, members), layout, root=True
        )

    def block_layout_type(self, name, members):
        """The layout type of a constant buffer whose members are given as :meth:`plan_cbuffer` takes them."""
        return struct_type(
            name,
            [
                (member[0], self.layout_type(member[1], (name,), member[2]))
                for member in members
            ],
            [member[3] for member in members],
            [member[4] if len(member) > 4 else None for member in members],
        )

    def plan_structured_element(self, raw_type, layout=HLSL_STRUCTURED_LAYOUT):
        """Storage of one element of a buffer laid out by HLSL structured-buffer or std430 rules.

        Returns ``(storage_type, read_conversion, write_conversion)``.
        """
        layout_type = self.layout_type(raw_type)
        if layout_type.kind == "array":
            raise HlslLayoutError("structured buffers of arrays are not supported")
        storage_type, _size, _alignment, read, write, _nested = self.value_storage(
            layout_type, layout
        )
        if layout_type.kind == "vector" and layout_type.components in (2, 4):
            # The element stride equals the vector size either way, and buffer
            # bases are aligned, so the natural vector type has the same layout.
            storage_type = storage_type[len("packed_") :]
            if read == storage_type:
                read = None
        return storage_type, read, write


def _innermost(layout_type):
    """The element type of a possibly nested array type."""
    while layout_type.kind == "array":
        layout_type = layout_type.element
    return layout_type


def metal_matrix_storage_definition(
    name, scalar, columns, rows, words, row_major=False, vector_words=4
):
    """A register-word struct for one matrix shape with its load and store helpers.

    The registers hold the columns of the matrix, or its rows when ``row_major``;
    consecutive registers start ``vector_words`` words apart.
    """
    logical = (
        f"float{columns}x{rows}"
        if scalar == "float"
        else f"crosstl_{scalar}{columns}x{rows}"
    )
    word = "uint" if scalar == "bool" else scalar
    guard = name.upper()
    loads = []
    stores = []
    for column in range(columns):
        if row_major:
            indices = [vector_words * row + column for row in range(rows)]
        else:
            indices = [vector_words * column + row for row in range(rows)]
        values = ", ".join(f"m.v[{index}]" for index in indices)
        if scalar == "bool":
            vector = f"bool{rows}(uint{rows}({values}))"
        else:
            vector = f"{scalar}{rows}({values})"
        loads.append(f"    result[{column}] = {vector};\n")
        for row, index in enumerate(indices):
            value = f"value[{column}][{row}]"
            if scalar == "bool":
                value = f"uint({value})"
            stores.append(f"    m.v[{index}] = {value};\n")
    return (
        f"#ifndef {guard}\n"
        f"#define {guard}\n"
        f"struct {name} {{\n    {word} v[{words}];\n}};\n"
        f"inline {logical} {name}_load({name} m) {{\n"
        f"    {logical} result;\n"
        f"{''.join(loads)}"
        "    return result;\n"
        "}\n"
        f"inline {name} {name}_store({logical} value) {{\n"
        f"    {name} m = {{}};\n"
        f"{''.join(stores)}"
        "    return m;\n"
        "}\n"
        "#endif\n"
    )


def _reference_helpers(name, element, place):
    """Functions that refer to element ``index`` of the array ``a`` held as structure ``name``: ``place``, where
    ``SPACE`` stands for the address space of ``a``."""
    return "".join(
        f"inline {space} {element}& {name}_at({space} {name}& a, int index) {{\n"
        f"    return {place.replace('SPACE', space)};\n"
        "}\n"
        for space in _REFERENCES
    )


def metal_guarded(name, text):
    """The definition ``text`` of ``name``, which several structures may ask for."""
    guard = name.upper()
    return f"#ifndef {guard}\n#define {guard}\n{text}#endif\n"


def metal_trimmed_array_storage_definition(name, scalar, width, words, step):
    """A register-word struct for a constant-buffer array of ``width``-component values ``step`` words apart and its
    element helper."""
    word = METAL_SCALAR_STORAGE[scalar][0]
    logical = scalar if scalar == "bool" else _value_type(word)
    logical += "" if width == 1 else str(width)
    values = ", ".join(
        (
            f"a.v[{step} * index]"
            if component == 0
            else f"a.v[{step} * index + {component}]"
        )
        for component in range(width)
    )
    if scalar == "bool":
        value = (
            f"bool({values})" if width == 1 else f"bool{width}(uint{width}({values}))"
        )
    else:
        value = values if width == 1 else f"{logical}({values})"
    guard = name.upper()
    return (
        f"#ifndef {guard}\n"
        f"#define {guard}\n"
        f"struct {name} {{\n    {word} v[{words}];\n}};\n"
        f"inline {logical} {name}_element({name} a, int index) {{\n"
        f"    return {value};\n"
        "}\n"
        "#endif\n"
    )
