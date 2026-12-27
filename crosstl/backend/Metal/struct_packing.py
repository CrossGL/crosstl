"""Packed structures, ``__attribute__((packed))`` and ``#pragma pack``, and members with an alignment of their own.

``alignas(16) float a;`` and ``__attribute__((aligned(16)))`` raise the alignment of one member, and with it that of
the structure (C++14 [dcl.align]). CrossGL has only a structure's alignment, ``@metal_alignas(N)``. When the raised
alignments leave every member at the offset it has without them, the structure takes the strictest one; any other
structure that the program uses is refused.

Packing lowers the alignment of a structure's members: ``packed`` to 1 byte and ``#pragma pack(N)`` to at most ``N``. The
importer dropped them, so a buffer of ``struct __attribute__((packed)) V { float weight; float2 position; }`` was read
with a 16-byte stride where Metal uses 12.

CrossGL has no packed structure. :func:`mark_pragma_packed_structs` writes the limit of an enclosing ``#pragma pack``
on each structure's head, and :func:`lower_struct_packing` spells each vector member that the limit moves as a packed
vector (``packed_float2``), which has the alignment of its element. A packed structure keeps the size of its members,
so a ``float3`` still takes 16 bytes and a ``packed_float3`` does not replace it. When the members then have the
offsets and the structure the size that Metal gives them, the structure is translated like one the source declares
that way. Any other packed structure that the program uses, such as one with a ``uint`` at an odd offset, is refused
with :class:`MetalPackedStructError`.
"""

from __future__ import annotations

import re

from ...translator.semantics.compiler_hints import is_compiler_hint
from .alignment_specifiers import MetalAlignedMemberError
from .MetalAst import StructNode, VariableNode

__all__ = [
    "MetalPackedStructError",
    "lower_struct_packing",
    "mark_pragma_packed_structs",
]

_PACK_LIMIT = "__crossgl_pack__"
_PRAGMA = re.compile(
    r"^[ \t]*#[ \t]*pragma[ \t]+pack[ \t]*\((?P<arguments>[^()\n]*)\)[^\n]*$",
    re.MULTILINE,
)
_HEAD = re.compile(r"\b(?:struct|union|class)\b(?=[^;(){}=<>]*\{)")
_VECTOR = re.compile(
    r"(?:metal\s*::\s*)?((?:bool|half|float|u?(?:char|short|int|long))[234])"
)


class MetalPackedStructError(ValueError):
    """A packed Metal structure whose layout CrossGL cannot declare."""

    project_diagnostic_code = "project.translate.metal-packed-struct"
    missing_capabilities = ("crossgl.packed-structures",)

    def __init__(self, name, reason):
        self.struct_name = name
        super().__init__(
            f"Metal packed structure '{name}' cannot be represented: {reason}"
        )


def _pack_limits(code):
    """``(position, limit)`` for each ``#pragma pack`` in ``code``: the limit that holds after it, 0 for none."""
    limits, limit, saved = [], 0, []
    for pragma in _PRAGMA.finditer(code):
        arguments = [
            part.strip()
            for part in pragma.group("arguments").split(",")
            if part.strip()
        ]
        action = arguments[0] if arguments else ""
        if action == "push":
            saved.append(limit)
        elif action == "pop":
            limit = saved.pop() if saved else 0
        if not arguments:
            limit = 0
        elif arguments[-1].isdigit():
            limit = int(arguments[-1])
        limits.append((pragma, limit))
    return limits


def mark_pragma_packed_structs(preprocessor, code):
    """Replace the ``#pragma pack`` directives of ``code`` by an attribute on each structure they apply to."""
    if "pack" not in code:
        return code
    limits = _pack_limits(code)
    if not limits:
        return code
    ignored_spans = preprocessor._find_comment_and_literal_spans(code)
    replacements = [(pragma.start(), pragma.end(), "") for pragma, _limit in limits]
    for index, (pragma, limit) in enumerate(limits):
        end = limits[index + 1][0].start() if index + 1 < len(limits) else len(code)
        if not limit:
            continue
        replacements.extend(
            (head.end(), head.end(), f" __attribute__(({_PACK_LIMIT}({limit})))")
            for head in _HEAD.finditer(code, pragma.end(), end)
            if preprocessor._containing_span(head.start(), ignored_spans) is None
        )
    return preprocessor._apply_text_replacements(code, sorted(replacements))


def _is_packing(attribute):
    name = str(getattr(attribute, "name", "")).rpartition("::")[2].strip("_")
    return name in ("packed", _PACK_LIMIT.strip("_"))


def _pack_limit(attributes):
    limits = [
        int(attribute.args[0]) if attribute.args else 1
        for attribute in attributes
        if _is_packing(attribute)
    ]
    return min(limits, default=0)


def _without_packing(attributes):
    return [
        attribute
        for attribute in attributes or ()
        if not _is_packing(attribute) and not is_compiler_hint(attribute.name)
    ]


def _limited(alignment, limit):
    return min(alignment, limit) if limit else alignment


def _layout(struct_node, placements):
    """The member offsets and size of a structure whose members have the sizes and alignments of ``placements``."""
    is_union = getattr(struct_node, "aggregate_kind", None) == "union"
    offsets, end, strictest = [], 0, 1
    for size, alignment in placements:
        start = 0 if is_union else -(-end // alignment) * alignment
        offsets.append(start)
        end = max(end, start + size)
        strictest = max(strictest, alignment)
    return offsets, -(-end // strictest) * strictest


def _lower_aligned_members(converter, struct_node, members):
    """Move the alignments of ``members`` to the structure, or raise :class:`MetalAlignedMemberError`."""
    alignments = [
        converter.metal_alignment_specifier_value(member.alignas) for member in members
    ]
    if None in alignments:
        raise MetalAlignedMemberError(
            struct_node.name, "an alignment does not fold to a power of two"
        )
    for member in members:
        member.alignas = []
    placements = [
        converter.metal_struct_member_layout(member, set(), struct_node.name)
        for member in members
    ]
    if None not in placements:
        raised = [
            (size, max(natural, alignment))
            for (size, natural), alignment in zip(placements, alignments)
        ]
        offsets, _size = _layout(struct_node, raised)
        if offsets != _layout(struct_node, placements)[0]:
            raise MetalAlignedMemberError(
                struct_node.name,
                "an alignment moves a member to an offset that CrossGL cannot declare",
            )
    elif any(alignments[1:]):
        raise MetalAlignedMemberError(
            struct_node.name, "the size of a member is not known here"
        )
    struct_node.alignas = [
        *(getattr(struct_node, "alignas", None) or ()),
        str(max(alignments)),
    ]


def _member_layout(converter, struct_node, member):
    layout = converter.metal_struct_member_layout(member, set(), struct_node.name)
    if layout is None:
        raise MetalPackedStructError(
            struct_node.name, f"the size of member '{member.name}' is not known here"
        )
    return layout


def _lower_packed_struct(converter, struct_node, members, limits):
    placements = [_member_layout(converter, struct_node, member) for member in members]
    wanted = _layout(
        struct_node,
        [
            (size, _limited(alignment, limit))
            for (size, alignment), limit in zip(placements, limits)
        ],
    )
    if wanted == _layout(struct_node, placements):
        return
    for index, (member, limit) in enumerate(zip(members, limits)):
        vector = _VECTOR.fullmatch(
            str(converter.resolve_type_alias(member.vtype)).strip()
        )
        if vector is not None and _limited(placements[index][1], limit) != (
            placements[index][1]
        ):
            member.vtype = f"packed_{vector.group(1)}"
            placements[index] = _member_layout(converter, struct_node, member)
    if wanted != _layout(struct_node, placements):
        raise MetalPackedStructError(
            struct_node.name,
            "a member lies at an offset that no CrossGL type of its size can have",
        )


def _is_used(ast, struct_node):
    """Whether anything in ``ast`` other than ``struct_node`` itself names the structure."""
    name = re.compile(rf"\b{re.escape(struct_node.name)}\b")
    seen, stack = {id(struct_node)}, [ast]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            if name.search(node):
                return True
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, (list, tuple, set, frozenset)):
            stack.extend(node)
        else:
            stack.extend(getattr(node, "__dict__", {}).values())
    return False


def lower_struct_packing(converter, ast, structs):
    """Spell the vectors of each packed structure as packed vectors and move member alignments to their structure.

    Raises :class:`MetalPackedStructError` or :class:`MetalAlignedMemberError` for a layout CrossGL cannot declare.
    """
    for struct_node in structs:
        if not isinstance(struct_node, StructNode):
            continue
        attributes = list(getattr(struct_node, "attributes", None) or ())
        limit = _pack_limit(attributes)
        members = [
            member
            for member in struct_node.members
            if isinstance(member, VariableNode)
            and "static" not in (getattr(member, "qualifiers", None) or ())
        ]
        limits = [
            _pack_limit(getattr(member, "attributes", None) or ()) or limit
            for member in members
        ]
        aligned = any(getattr(member, "alignas", None) for member in members)
        if not (aligned or any(limits)):
            continue
        if not _is_used(ast, struct_node):
            for member in members:
                member.alignas = []
            continue
        if aligned:
            if any(limits):
                raise MetalAlignedMemberError(struct_node.name, "it is also packed")
            _lower_aligned_members(converter, struct_node, members)
            continue
        if getattr(struct_node, "base_types", None):
            raise MetalPackedStructError(struct_node.name, "it has a base structure")
        struct_node.attributes = _without_packing(attributes)
        for member in members:
            member.attributes = _without_packing(member.attributes)
        _lower_packed_struct(converter, struct_node, members, limits)
