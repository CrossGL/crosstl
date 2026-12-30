"""Validate retained source union layouts for word-based target storage."""

import re

from ..ast import ArrayType, StructNode
from .array_utils import evaluate_literal_int_expression, split_array_type_suffix

# Sub-word scalar elements that a fixed array can pack into canonical 32-bit
# words: CrossGL element type -> (lane element, lane width in bits). Lane ``i``
# occupies bits ``(i % lanes_per_word) * width`` of word ``i / lanes_per_word``,
# which is the little-endian byte order the union contract requires.
LANE_ELEMENTS = {
    "u8": ("uint8", 8),
    "i8": ("int8", 8),
    "u16": ("uint16", 16),
    "i16": ("int16", 16),
    "f16": ("float16", 16),
    "uint8": ("uint8", 8),
    "int8": ("int8", 8),
    "uint16": ("uint16", 16),
    "int16": ("int16", 16),
    "half": ("float16", 16),
    "float16": ("float16", 16),
    "bfloat16": ("bfloat16", 16),
    "bool": ("bool", 8),
}


# The CrossGL type that stores a union of each supported size: 32-bit words, or one 16-bit value.
_STORAGE_TYPES = {2: "uint16", 4: "uint", 8: "uvec2", 16: "uvec4"}
WORD_STORAGE_SIZES = frozenset(_STORAGE_TYPES)


def union_storage_field(node):
    """The name of the 32-bit words a union structure is stored as, which no member of it has."""
    names = {getattr(member, "name", None) for member in node.members or []}
    field, suffix = "CrossGLUnionStorage", 2
    while field in names:
        field, suffix = f"CrossGLUnionStorage{suffix}", suffix + 1
    return field


def union_size(node):
    """The size in bytes of a union structure, or ``None`` for any other structure."""
    attribute = UnionLayoutCollector.attribute(node, "union_layout")
    arguments = list(getattr(attribute, "arguments", None) or [])
    return getattr(arguments[0], "value", None) if arguments else None


def union_alignment(node):
    """The alignment in bytes of a union structure in its source language."""
    arguments = UnionLayoutCollector.attribute(node, "union_layout").arguments
    value = getattr(arguments[1], "value", None) if len(arguments) > 1 else None
    return value or union_size(node)


def has_word_storage(node):
    """Whether targets without unions can declare the union structure ``node`` wherever a program holds one."""
    size = union_size(node)
    return size in WORD_STORAGE_SIZES and union_alignment(node) == size


def valid_union_lane_layout(node, member):
    """Whether lowering the union may discard this member's lane array declaration.

    Both the lane pass and the local pointer fallback address an array at
    byte zero. Check its contract before either can remove that evidence.
    A smaller array is valid in a larger union when its own size matches.
    """
    held = member.member_type
    if not isinstance(held, ArrayType):
        return True
    lane = LANE_ELEMENTS.get(getattr(held.element_type, "name", None))
    if lane is None:
        return True
    layout = UnionLayoutCollector.attribute(node, "union_layout").arguments
    placement = UnionLayoutCollector.attribute(member, "union_member_layout")
    args = getattr(placement, "arguments", None) or []
    if len(layout) != 4 or len(args) != 3:
        return False
    size, alignment = map(evaluate_literal_int_expression, layout[:2])
    order = getattr(layout[2], "name", getattr(layout[2], "value", layout[2]))
    offset, extent, boundary = map(evaluate_literal_int_expression, args)
    count = evaluate_literal_int_expression(held.size)
    return (
        str(order).lower() == "little_endian"
        and offset == 0
        and count is not None
        and count > 0
        and extent == count * lane[1] // 8
        and size is not None
        and size >= extent
        and boundary is not None
        and boundary > 0
        and alignment is not None
        and alignment > 0
        and size % alignment == 0
        and alignment % boundary == 0
    )


def union_block_members(node):
    """The members of a union structure where a constant block places it: its words, ``(name, type)``.

    ``None`` for any other structure, whose members the block places one after another.
    """
    storage = _STORAGE_TYPES.get(union_size(node))
    return None if storage is None else [(union_storage_field(node), storage)]


def is_lane_kind(kind):
    return str(kind).endswith("_lane_array") or str(kind).endswith("_lane")


class UnionLayoutCollector:
    """Collect overlapping value views without changing the source member types."""

    def __init__(self, generator, error, static_member):
        self.generator = generator
        self.error = error
        self.static_member = static_member

    @staticmethod
    def attribute(node, name):
        return next(
            (
                attribute
                for attribute in getattr(node, "attributes", []) or []
                if str(getattr(attribute, "name", "")).lower() == name
            ),
            None,
        )

    def layout_int(self, attribute, index):
        arguments = list(getattr(attribute, "arguments", []) or [])
        if index >= len(arguments):
            return None
        return evaluate_literal_int_expression(
            arguments[index], self.generator.literal_int_constants
        )

    def layout_name(self, attribute, index):
        arguments = list(getattr(attribute, "arguments", []) or [])
        if index >= len(arguments):
            return None
        value = self.generator.attribute_value_to_string(arguments[index])
        return str(value).strip().lower() if value is not None else None

    def collect(self, structs):
        layouts = {}
        for node in structs or []:
            if not isinstance(node, StructNode):
                continue
            attribute = self.attribute(node, "union_layout")
            if attribute is None:
                continue

            arguments = list(getattr(attribute, "arguments", []) or [])
            if len(arguments) != 4:
                raise self.error(
                    node,
                    reason="layout-contract-malformed",
                    detail="@union_layout requires size, alignment, byte order, and ABI",
                )
            size = self.layout_int(attribute, 0)
            alignment = self.layout_int(attribute, 1)
            byte_order = self.layout_name(attribute, 2)
            source_abi = self.layout_name(attribute, 3)
            if not size or not alignment:
                raise self.error(
                    node,
                    reason="source-layout-unresolved",
                    detail="the source ABI did not provide a concrete size and alignment",
                    size=size,
                    alignment=alignment,
                )
            if size not in _STORAGE_TYPES:
                raise self.error(
                    node,
                    reason="storage-size-unsupported",
                    detail=(
                        f"{size}-byte storage is outside the supported 2/4/8/16-byte "
                        "value contract"
                    ),
                    size=size,
                    alignment=alignment,
                )
            if alignment != size:
                raise self.error(
                    node,
                    reason="aggregate-alignment-unsupported",
                    detail=(
                        f"{size}-byte storage with {alignment}-byte alignment may "
                        "change enclosing aggregate layout"
                    ),
                    size=size,
                    alignment=alignment,
                )
            if byte_order != "little_endian":
                raise self.error(
                    node,
                    reason="byte-order-unsupported",
                    detail=f"byte order '{byte_order or '<missing>'}' is not supported",
                    size=size,
                    alignment=alignment,
                )
            if not source_abi:
                raise self.error(
                    node,
                    reason="source-abi-missing",
                    detail="the retained union contract has no source ABI",
                    size=size,
                    alignment=alignment,
                )

            word_count = max(1, size // 4)
            storage_type = self.generator.map_type(_STORAGE_TYPES[size])
            storage_field = union_storage_field(node)

            members = {}
            for member in getattr(node, "members", []) or []:
                if self.static_member(member):
                    continue
                member_name = getattr(member, "name", None)
                if not member_name:
                    raise self.error(
                        node,
                        reason="anonymous-member-unsupported",
                        detail="anonymous instance members are not representable",
                        member=member,
                        size=size,
                        alignment=alignment,
                    )
                member_attribute = self.attribute(member, "union_member_layout")
                if (
                    member_attribute is None
                    or len(list(getattr(member_attribute, "arguments", []) or [])) != 3
                ):
                    raise self.error(
                        node,
                        reason="member-layout-missing",
                        detail="the retained member layout is missing or malformed",
                        member=member,
                        size=size,
                        alignment=alignment,
                    )
                offset = self.layout_int(member_attribute, 0)
                member_size = self.layout_int(member_attribute, 1)
                member_alignment = self.layout_int(member_attribute, 2)
                member_type = self.generator.struct_member_types.get(node.name, {}).get(
                    member_name
                )
                if offset != 0:
                    raise self.error(
                        node,
                        reason="member-offset-unsupported",
                        detail=f"member offset {offset!r} does not alias byte zero",
                        member=member,
                        member_type=member_type,
                        size=size,
                        alignment=alignment,
                    )
                if member_size != size:
                    raise self.error(
                        node,
                        reason="member-size-mismatch",
                        detail=(
                            f"member size {member_size!r} does not cover the full "
                            f"{size}-byte canonical storage"
                        ),
                        member=member,
                        member_type=member_type,
                        size=size,
                        alignment=alignment,
                    )
                if (
                    not member_alignment
                    or member_alignment > alignment
                    or alignment % member_alignment != 0
                ):
                    raise self.error(
                        node,
                        reason="member-alignment-unsupported",
                        detail=(
                            f"member alignment {member_alignment!r} is incompatible "
                            f"with aggregate alignment {alignment}"
                        ),
                        member=member,
                        member_type=member_type,
                        size=size,
                        alignment=alignment,
                    )
                member_storage = self.member_storage_kind(
                    node,
                    member,
                    member_type,
                    word_count,
                    size,
                    alignment,
                )
                member_storage["node"] = member
                members[member_name] = member_storage

            if not members:
                raise self.error(
                    node,
                    reason="empty-union-unsupported",
                    detail="the union has no instance members",
                    size=size,
                    alignment=alignment,
                )
            # The words themselves, which the passes that copy a whole union read and write.
            members[storage_field] = {
                "kind": "uint32",
                "type": _STORAGE_TYPES[size],
                "node": node,
            }
            self.generator.struct_member_types.setdefault(node.name, {})[
                storage_field
            ] = _STORAGE_TYPES[size]
            layouts[node.name] = {
                "name": node.name,
                "size": size,
                "alignment": alignment,
                "byte_order": byte_order,
                "source_abi": source_abi,
                "word_count": word_count,
                "storage_type": storage_type,
                "storage_field": storage_field,
                "members": members,
                "node": node,
            }
        return layouts

    def member_storage_kind(
        self,
        node,
        member,
        member_type,
        word_count,
        size,
        alignment,
    ):
        type_name = str(member_type or "").strip()
        base_type, array_suffix = split_array_type_suffix(type_name)
        base_type = str(base_type).strip()
        extent = None
        if array_suffix:
            match = re.fullmatch(r"\[([1-9][0-9]*)\]", array_suffix)
            if match is None:
                raise self.error(
                    node,
                    reason="member-array-shape-unsupported",
                    detail=(
                        f"member type '{type_name}' is not a one-dimensional "
                        "literal fixed array"
                    ),
                    member=member,
                    member_type=type_name,
                    size=size,
                    alignment=alignment,
                )
            extent = int(match.group(1))
            lane = LANE_ELEMENTS.get(base_type)
            if lane is not None:
                element, lane_bits = lane
                lanes = size * 8 // lane_bits
                if extent != lanes:
                    raise self.error(
                        node,
                        reason="member-storage-shape-mismatch",
                        detail=(
                            f"packed lane view '{type_name}' does not provide "
                            f"exactly {lanes} {lane_bits}-bit lanes"
                        ),
                        member=member,
                        member_type=type_name,
                        size=size,
                        alignment=alignment,
                    )
                return {
                    "kind": f"{element}_lane_array",
                    "type": type_name,
                    "extent": extent,
                    "element": element,
                    "lane_bits": lane_bits,
                }
            if word_count == 1:
                raise self.error(
                    node,
                    reason="single-word-array-member-unsupported",
                    detail=(
                        "single-word canonical storage cannot preserve dynamic "
                        f"indexing of '{type_name}'"
                    ),
                    member=member,
                    member_type=type_name,
                    size=size,
                    alignment=alignment,
                )

        if base_type == "u8vec4":
            if extent is None and word_count == 1:
                return {"kind": "u8x4", "type": type_name}
            if extent == word_count:
                return {
                    "kind": "u8x4_array",
                    "type": type_name,
                    "extent": extent,
                }
            raise self.error(
                node,
                reason="member-storage-shape-mismatch",
                detail=(
                    f"byte-vector view '{type_name}' does not provide one u8vec4 "
                    f"per canonical word ({word_count} required)"
                ),
                member=member,
                member_type=type_name,
                size=size,
                alignment=alignment,
            )

        if base_type == "u16vec2" and getattr(
            self.generator, "union_u16_lane_views", False
        ):
            if extent is None and word_count == 1:
                return {"kind": "u16x2", "type": type_name}
            if extent == word_count:
                return {
                    "kind": "u16x2_array",
                    "type": type_name,
                    "extent": extent,
                }
            raise self.error(
                node,
                reason="member-storage-shape-mismatch",
                detail=(
                    f"16-bit lane view '{type_name}' does not provide one u16vec2 "
                    f"per canonical word ({word_count} required)"
                ),
                member=member,
                member_type=type_name,
                size=size,
                alignment=alignment,
            )

        mapped_base = self.generator.map_type(base_type)
        vector = re.fullmatch(r"([uib]?)vec([234])", mapped_base)
        if vector:
            family = {"": "float", "u": "uint", "i": "int", "b": "bool"}[vector[1]]
            mapped_base = f"{family}{vector[2]}"
        if mapped_base == "bool4":
            if extent is None and word_count == 1:
                return {"kind": "bool8x4", "type": type_name}
            if extent == word_count:
                return {
                    "kind": "bool8x4_array",
                    "type": type_name,
                    "extent": extent,
                }
            raise self.error(
                node,
                reason="member-storage-shape-mismatch",
                detail=(
                    f"Boolean-vector view '{type_name}' does not provide one "
                    f"four-byte bool4 per canonical word ({word_count} required)"
                ),
                member=member,
                member_type=type_name,
                size=size,
                alignment=alignment,
            )

        scalar_match = re.fullmatch(r"(uint|int|float)([234])?", mapped_base)
        if scalar_match is None:
            supported = "32-bit scalar/vector or u8vec4 word view"
            if getattr(self.generator, "union_u16_lane_views", False):
                supported = "32-bit scalar/vector or u8vec4/u16vec2 word view"
            raise self.error(
                node,
                reason="member-shape-unsupported",
                detail=(f"member type '{type_name}' is not a supported {supported}"),
                member=member,
                member_type=type_name,
                size=size,
                alignment=alignment,
            )
        component_kind, width_text = scalar_match.groups()
        width = int(width_text) if width_text else 1
        if extent is not None:
            if width != 1 or extent != word_count:
                raise self.error(
                    node,
                    reason="member-storage-shape-mismatch",
                    detail=(
                        f"word-array view '{type_name}' does not provide exactly "
                        f"{word_count} scalar words"
                    ),
                    member=member,
                    member_type=type_name,
                    size=size,
                    alignment=alignment,
                )
            return {
                "kind": f"{component_kind}32_array",
                "type": type_name,
                "extent": extent,
            }
        if width != word_count:
            raise self.error(
                node,
                reason="member-storage-shape-mismatch",
                detail=(
                    f"member type '{type_name}' exposes {width} words but the "
                    f"canonical storage contains {word_count}"
                ),
                member=member,
                member_type=type_name,
                size=size,
                alignment=alignment,
            )
        return {"kind": f"{component_kind}32", "type": type_name}
