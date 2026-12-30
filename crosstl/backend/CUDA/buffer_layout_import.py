"""The CrossGL buffer layout that reproduces the bytes of a CUDA or HIP kernel buffer element.

A CUDA buffer element is laid out by C++ rules with the sizes and alignments of CUDA's built-in vector types (CUDA C++
Programming Guide, "Built-in Vector Types"): a two-component vector is aligned to its size, a four-component one to
its size but at most 16 bytes, and a three-component vector to its scalar, so ``float3`` takes 12 bytes at four-byte
alignment. HIP's vector types keep these sizes and alignments. The other targets lay out a CrossGL ``vec3`` with 16
bytes of stride (GLSL 4.60 section 7.6.2.2 for std430, MSL 3.2 table 2.4), so a ``const float3 *`` kernel argument was
read at other offsets than the ones the host wrote, and ``struct { float a; float2 b; }`` took 12 bytes in HLSL
structured buffers (D3D11.3 functional specification section 5.3.7) against CUDA's 16.

:class:`KernelBufferLayouts` computes the CUDA layout of each kernel buffer's element type from the CrossGL type
the importer emits, compares it with the HLSL structured-buffer, std430 and natural MSL layouts of that type, and
names the ``@buffer_layout`` the parameter needs:

* an element that all four rule sets lay out alike keeps CrossGL's default (``None``), and so does a lone ``bool``
  scalar or vector, whose one-byte storage the host binding contract reports;
* an element whose CUDA layout is the HLSL structured-buffer layout is marked ``hlsl_structured``;
* an element whose CUDA layout is the natural MSL layout of its CrossGL type is marked ``metal``; where that needs
  the three-component vector members of its structs stored as packed vectors, those members are spelled
  ``@ packed`` (:mod:`crosstl.translator.codegen.buffer_member_layout`), which MSL places at their scalar
  alignment like CUDA;
* any other element is refused with :class:`KernelBufferLayoutError`, and so is an element whose layout depends on
  the alignment of a four-component 64-bit vector, which is 16 bytes for CUDA's ``double4`` and 32 for CUDA 13's
  ``double4_32a``, and an element holding a struct whose declared alignment (``__align__``, ``alignas``) CrossGL
  does not keep.

Every target then reproduces the marked layout (:mod:`crosstl.translator.semantics.structured_layouts` and the
Metal generator's packed storage).

OpenCL C aligns every vector to its size, and a three-component vector takes the size of four (OpenCL C 3.0 sections
6.3.5 and 6.11.1), which is MSL's natural layout. Its importer plans with ``rules="opencl"``, where an element that std430
lays out alike keeps CrossGL's default, as an unmarked buffer has std430's offsets.

The plain values of a CUDA or HIP kernel are passed as one structure of the kernel's own (``argument_blocks``). std140 is
the default of that block, and ``metal``, with ``@packed`` three-component vectors, is what it is marked with otherwise.

A record's ``packed``, ``aligned`` and ``#pragma pack`` attributes (:class:`RecordAttributes`) move its members and its end
the way GCC and Clang document them; an attribute that is not understood is refused rather than dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from .aligned_records import pad_aligned_records

__all__ = [
    "HLSL_STRUCTURED",
    "METAL",
    "EmittedBufferLayouts",
    "KernelBufferLayoutError",
    "KernelBufferLayouts",
    "MemberPlacement",
    "RecordAttributes",
    "declared_placement",
    "record_alignment",
    "record_attributes",
]

HLSL_STRUCTURED = "hlsl_structured"
METAL = "metal"
# The layouts of the source languages, which honour a struct's declared alignment.
_SOURCE_RULES = frozenset({"cuda", "cuda32", "opencl", "rust"})

_SCALAR_BYTES = {
    "bool": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "f16": 2,
    "i32": 4,
    "u32": 4,
    "f32": 4,
    "i64": 8,
    "u64": 8,
    "f64": 8,
}
_VECTOR = re.compile(r"^vec([234])<(\w+)>$")
_ARRAY = re.compile(r"^array<(.+),(\d+)>$")
_MATRIX = re.compile(r"^mat([234])x([234])<(\w+)>$")
# The spellings of one layout attribute, without spaces.
_ALIGNMENT = re.compile(r"^(?:__align__|alignas|aligned|__aligned__)\((\d+)\)$")
_PACK = re.compile(r"^pragma_pack\((\d+)\)$")
_GNU_ATTRIBUTES = re.compile(r"^__attribute(?:__)?\(\((.*)\)\)$")


class KernelBufferLayoutError(TranslationDiagnostic):
    """A CUDA, HIP or OpenCL C kernel buffer whose element layout no CrossGL buffer layout reproduces."""

    code = f"{CODE_PREFIX}kernel-buffer-layout-unsupported"


# A pointer inside a value that a kernel takes. Elsewhere its type has no layout, because a buffer cannot hold one.
_POINTER_BYTES = 8
_POINTER = re.compile(r"ptr<(.+)>")
_UNIFORM = re.compile(r"\bvar<uniform> \w+: (\w+)")
_ARGUMENT = ("a kernel's argument",)


class _Unknown(Exception):
    """The element type has a part this module does not model."""


@dataclass(frozen=True)
class _Type:
    form: str  # scalar, vector, matrix (an array of columns), array or struct
    size: int = 0  # bytes per scalar
    lanes: int = 1
    boolean: bool = False
    floating: bool = False  # 32-bit floating point
    # Whether the source aligns the vector to less than MSL does, as every C-like source does with three components.
    packable: bool = False
    element: _Type | None = None
    count: int = 0
    name: str = ""
    members: tuple = ()
    alignment: int = 0  # a struct's declared alignment, 0 when none
    union: bool = False  # a struct whose members all start at offset 0
    pack: int = (
        0  # the largest alignment a struct's members keep, 0 when they keep their own
    )
    placements: tuple = ()  # the MemberPlacement of each member


# What a structure can have besides layout attributes that moves its members.
BIT_FIELD = "a bit-field width"
VIRTUAL_TABLE = "a pointer to its virtual functions"


@dataclass(frozen=True)
class RecordAttributes:
    """The layout attributes of a record or of one of its members.

    ``alignment`` is the largest declared alignment, 0 when there is none; ``pack`` the largest alignment members keep,
    1 for ``packed`` and 0 without one; ``unmodelled`` the first attribute that changes the layout in a way that is not
    understood, such as an alignment that is not a literal, empty when there is none.
    """

    alignment: int = 0
    pack: int = 0
    unmodelled: str = ""

    @classmethod
    def read(cls, attributes):
        alignment, pack, unmodelled = 0, 0, ""
        for attribute in attributes or ():
            if attribute in (BIT_FIELD, VIRTUAL_TABLE):
                unmodelled = unmodelled or attribute
                continue
            for item in _attribute_items(re.sub(r"\s+", "", str(attribute))):
                if "align" not in item.lower() and "pack" not in item.lower():
                    continue
                aligned, packed = _ALIGNMENT.match(item), _PACK.match(item)
                if aligned is not None:
                    alignment = max(alignment, int(aligned.group(1)))
                elif packed is not None or item in ("packed", "__packed__"):
                    limit = 1 if packed is None else int(packed.group(1))
                    pack = min(pack or limit, limit)
                else:
                    unmodelled = unmodelled or str(attribute).strip()
        return cls(alignment, pack, unmodelled)

    def place(self, alignment):
        """The alignment of something these attributes are written on, whose own alignment is ``alignment``."""
        return max(min(alignment, self.pack or alignment), self.alignment)


def _attribute_items(text):
    """The attributes in ``text``, which has no spaces: ``__attribute__((packed,aligned(4)))`` holds two."""
    match = _GNU_ATTRIBUTES.match(text)
    if match is None:
        return [text]
    items, depth = [""], 0
    for character in match.group(1):
        depth += {"(": 1, ")": -1}.get(character, 0)
        if character == "," and depth == 0:
            items.append("")
        else:
            items[-1] += character
    return items


@dataclass(frozen=True)
class MemberPlacement:
    """What a member's CrossGL type does not say about where its record stores it.

    ``alignment`` is the alignment of the member's source type where its CrossGL type has a smaller one, else 0, and
    ``attributes`` the member's own layout attributes.
    """

    alignment: int = 0
    attributes: RecordAttributes = RecordAttributes()


_PLAIN_MEMBER = MemberPlacement()


def declared_placement(member):
    """The :class:`MemberPlacement` of a structure member of the CUDA parser, from its ``layout_specifiers``."""
    specifiers = getattr(member, "layout_specifiers", None)
    if not specifiers:
        return _PLAIN_MEMBER
    return MemberPlacement(attributes=RecordAttributes.read(specifiers))


def record_attributes(record):
    """What changes the layout of ``record``: its attributes, and the table that its virtual functions need."""
    attributes = list(getattr(record, "attributes", None) or [])
    bases = getattr(record, "flattened_bases", None) or []
    if getattr(record, "has_virtual_functions", False):
        attributes.append(VIRTUAL_TABLE)
    for base in bases:
        attributes += [
            f"packed base '{base.name}'" if "pack" in item else item
            for item in record_attributes(base)
        ]
    return attributes


@dataclass
class _Struct:
    members: tuple  # ((CrossGL type text, name[, MemberPlacement]), ...)
    alignment: int = 0
    pack: int = 0
    unmodelled: str = ""  # why this module cannot place the struct's declared layout, empty when it can
    union: bool = False


def _round(value, alignment):
    return -(-value // alignment) * alignment


def _vector(size, lanes, rules, packed, floating=False):
    """``(size, alignment)`` of a vector of ``lanes`` scalars of ``size`` bytes under ``rules``."""
    if lanes == 1 or rules == "hlsl":
        return size * lanes, size
    if rules in ("cuda", "cuda32"):
        if lanes == 3:
            return size * 3, size
        extent = size * lanes
        return extent, min(extent, 32 if rules == "cuda32" else 16)
    if rules == "rust":
        # glam aligns ``Vec4`` to 16 bytes and every other vector to its component.
        return size * lanes, 16 if lanes == 4 and floating else size
    if rules in ("metal", "opencl"):
        if packed:
            return size * lanes, size
        extent = size * (4 if lanes == 3 else lanes)
        return extent, extent
    return size * lanes, size * (2 if lanes == 2 else 4)


def _packable(node):
    """Whether a struct member of type ``node`` has a packed MSL form the source's layout needs."""
    while node.form == "array":
        node = node.element
    return node.form == "vector" and node.packable


def _place(node, rules, packed_structs, packed=False):
    """``(size, alignment, leaves)`` of ``node`` under ``rules``; ``leaves`` are ``(offset, width)`` of its scalars."""
    scalar = 4 if node.boolean and rules in ("hlsl", "std430", "std140") else node.size
    if node.form == "scalar":
        return scalar, scalar, ((0, scalar),)
    if node.form == "vector":
        size, alignment = _vector(scalar, node.lanes, rules, packed, node.floating)
        return (
            size,
            alignment,
            tuple((scalar * lane, scalar) for lane in range(node.lanes)),
        )
    if node.form in ("array", "matrix"):
        size, alignment, leaves = _place(node.element, rules, packed_structs, packed)
        if rules == "std140":
            alignment = max(alignment, 16)
        elif rules == "rust" and node.form == "matrix" and node.count == 2:
            alignment = 16  # glam's Mat2
        stride = (
            size
            if node.form == "matrix" and rules == "rust"
            else _round(size, alignment)
        )
        return (
            stride * node.count,
            alignment,
            tuple(
                (index * stride + offset, width)
                for index in range(node.count)
                for offset, width in leaves
            ),
        )
    offset, alignment, leaves = 0, 1, []
    pack = rules == "metal" and node.name in packed_structs
    placements = node.placements if rules in _SOURCE_RULES else ()
    for index, member in enumerate(node.members):
        size, member_alignment, member_leaves = _place(
            member, rules, packed_structs, pack and _packable(member)
        )
        if placements:
            placement = placements[index]
            member_alignment = max(member_alignment, placement.alignment)
            member_alignment = min(member_alignment, node.pack or member_alignment)
            member_alignment = placement.attributes.place(member_alignment)
        if node.union:
            # The members of a union overlap from byte 0; the union is as large as its largest member.
            leaves.extend(member_leaves)
            offset = max(offset, size)
        else:
            offset = _round(offset, member_alignment)
            leaves.extend((offset + start, width) for start, width in member_leaves)
            offset += size
        alignment = max(alignment, member_alignment)
    if rules in _SOURCE_RULES:
        alignment = max(alignment, node.alignment)
    elif rules == "std140":
        alignment = max(alignment, 16)
    return _round(offset, alignment), alignment, tuple(leaves)


def _layout(node, rules, packed_structs=frozenset()):
    size, alignment, leaves = _place(node, rules, packed_structs)
    return _round(size, alignment), leaves


def record_alignment(attributes):
    """``(alignment, unmodelled)`` of a union's ``__align__``, ``alignas`` and ``aligned`` attributes.

    ``alignment`` is the largest declared alignment, 0 when there is none, and ``unmodelled`` is the first attribute
    that changes the union's layout in a way its importer does not model (``packed``, or an alignment that is not a
    literal), empty when there is none.
    """
    for attribute in attributes or ():
        read = RecordAttributes.read((attribute,))
        if read.pack or read.unmodelled:
            return 0, str(attribute).strip()
    return RecordAttributes.read(attributes).alignment, ""


def _struct_names(node):
    if node.form == "array":
        yield from _struct_names(node.element)
    elif node.form == "struct":
        yield node.name
        for member in node.members:
            yield from _struct_names(member)


def _placement(member):
    return member[2] if len(member) > 2 else _PLAIN_MEMBER


@dataclass
class KernelBufferLayouts:
    """The ``@buffer_layout`` of each kernel buffer element and the struct members CrossGL stores packed.

    ``structs`` maps CrossGL struct names to ``(members, attributes, union)``, members being ``(type text, name)``
    pairs, with a :class:`MemberPlacement` where the type does not say it all, attributes the source's struct attributes and ``union`` whether the record is a union, whose overlapping
    storage CrossGL does not keep; ``aliases`` maps type alias names to CrossGL type text; ``label`` names the source
    language in diagnostics.
    """

    structs: dict
    aliases: dict = field(default_factory=dict)
    label: str = "CUDA"
    rules: str = (
        "cuda"  # the source's layout: "cuda", which HIP shares, "opencl" or "rust"
    )
    packed_structs: set = field(default_factory=set)
    layouts: dict = field(default_factory=dict)
    # The structures, among ``structs``, that stand for the plain values of a kernel.
    argument_blocks: frozenset = frozenset()
    # The first entry of ``resolving`` for the types that may hold pointers.
    pointer_owners: set = field(default_factory=lambda: {_ARGUMENT})

    def __post_init__(self):
        self.structs = {
            name: self._struct(*entry) for name, entry in self.structs.items()
        }

    @staticmethod
    def _struct(members, attributes, union=False):
        read = RecordAttributes.read(attributes)
        unmodelled = read.unmodelled
        for member in members:
            unmodelled = unmodelled or _placement(member).attributes.unmodelled
        if unmodelled:
            unmodelled = (
                f"it has {unmodelled}, which no CrossGL buffer layout has"
                if unmodelled in (BIT_FIELD, VIRTUAL_TABLE)
                else f"its layout attribute {unmodelled} has no CrossGL buffer layout"
            )
        return _Struct(
            tuple(members), read.alignment, read.pack, unmodelled, bool(union)
        )

    def plan(self, elements):
        """Decide the layout of every ``(context, element type text)`` in ``elements``.

        Raises :class:`KernelBufferLayoutError` for an element no CrossGL buffer layout reproduces.
        """
        nodes = []
        for context, text in elements:
            key = self._key(text)
            try:
                node = self._type(key, ())
            except _Unknown:
                continue
            nodes.append((context, key, node))
            if key not in self.layouts:
                self.layouts[key] = self._decide(context, node)
        # Packing a struct's members for one buffer changes the MSL layout of every buffer that holds it, and a
        # struct that one buffer holds in HLSL's layout and another in MSL's has one declaration on Metal. Both
        # only pack more structs and move buffers from the HLSL layout to MSL's, so the loop ends.
        while True:
            state = (frozenset(self.packed_structs), tuple(self.layouts.items()))
            for context, key, node in nodes:
                self.layouts[key] = self._confirm(context, node, self.layouts[key])
            self._separate(nodes)
            if state == (frozenset(self.packed_structs), tuple(self.layouts.items())):
                return

    def _separate(self, nodes):
        """Give the MSL layout to every HLSL-layout buffer that shares a struct with an MSL-layout buffer.

        The Metal generator declares the structs of an ``hlsl_structured`` buffer with packed storage at scalar
        alignment, which would move them inside the ``metal`` buffers that hold them too.
        """
        metal_structs = {
            name
            for _context, key, node in nodes
            if self.layouts[key] == METAL
            for name in _struct_names(node)
        }
        for context, key, node in nodes:
            names = set(_struct_names(node))
            if self.layouts[key] != HLSL_STRUCTURED or not names & metal_structs:
                continue
            packed = self.packed_structs | names
            if _layout(node, self.rules) != _layout(node, "metal", packed):
                shared = sorted(names & metal_structs)[0]
                self._refuse(
                    context,
                    f"its element holds struct {shared}, which another buffer needs in MSL's layout, and the "
                    f"{self.label} layout of its element is not MSL's",
                )
            self.packed_structs.update(names)
            self.layouts[key] = METAL

    def layout(self, text):
        """The ``@buffer_layout`` value for a buffer of element type ``text``, or ``None``."""
        return self.layouts.get(self._key(text))

    def packed_member(self, struct_name, member_text):
        """Whether a member of ``struct_name`` with CrossGL type ``member_text`` is spelled ``@ packed``."""
        if struct_name not in self.packed_structs:
            return False
        try:
            return _packable(self._type(self._key(member_text), ()))
        except _Unknown:
            return False

    def models(self, text):
        """Whether the parts of ``text``, the type of a kernel's argument, all have a layout this module knows."""
        try:
            self._type(self._key(text), _ARGUMENT)
        except _Unknown:
            return False
        return True

    def declares_alignment(self, name):
        """Whether structure ``name`` or one of its members is written with an alignment."""
        struct = self.structs[name]
        return bool(
            struct.alignment
            or any(_placement(m).attributes.alignment for m in struct.members)
        )

    def structure_names(self, text):
        """The structures that type ``text`` holds, itself first, or none where a part of it has no layout."""
        try:
            return list(_struct_names(self._type(self._key(text), _ARGUMENT)))
        except _Unknown:
            return []

    def alignment_gaps(self, name):
        """``{member index: bytes}`` of the gaps before the members of ``name``, and before its end, that its
        CrossGL type does not have; empty where bytes cannot make the two layouts agree.
        """
        node = self._type(name, _ARGUMENT)
        packs = self.rules in ("cuda", "cuda32")
        names = frozenset(_struct_names(node)) if packs else frozenset()
        gaps, offset, widest, natural = {}, 0, 1, 1
        for index, (member, placement) in enumerate(zip(node.members, node.placements)):
            size, alignment, _leaves = _place(member, self.rules, names)
            plain_size, plain, _leaves = _place(
                member, "metal", names, packs and _packable(member)
            )
            alignment = max(alignment, placement.alignment)
            alignment = placement.attributes.place(
                min(alignment, node.pack or alignment)
            )
            start = _round(offset, alignment)
            if size != plain_size or start < _round(offset, plain) or start % plain:
                return {}
            if start != _round(offset, plain):
                gaps[index] = start - offset
            offset = start + size
            widest, natural = max(widest, alignment), max(natural, plain)
        end = _round(offset, max(widest, node.alignment))
        if end % natural:
            return {}
        if end != _round(offset, natural):
            gaps[len(node.members)] = end - offset
        return gaps

    @staticmethod
    def _key(text):
        return re.sub(r"\s+", "", str(text or ""))

    def _type(self, text, resolving):
        if text in _SCALAR_BYTES:
            return _Type("scalar", _SCALAR_BYTES[text], boolean=text == "bool")
        if text.startswith("ptr<") and resolving[:1] in self.pointer_owners:
            return _Type("scalar", _POINTER_BYTES)
        match = _VECTOR.match(text)
        if match is not None:
            scalar = match.group(2)
            if scalar not in _SCALAR_BYTES:
                raise _Unknown(text)
            return _Type(
                "vector",
                _SCALAR_BYTES[scalar],
                int(match.group(1)),
                boolean=scalar == "bool",
                floating=scalar == "f32",
                packable=match.group(1) == "3"
                or (
                    self.rules == "rust" and (match.group(1) == "2" or scalar != "f32")
                ),
            )
        match = _MATRIX.match(text)
        if match is not None:
            column = self._type(f"vec{match.group(2)}<{match.group(3)}>", ())
            column = replace(column, packable=False)
            return _Type("matrix", element=column, count=int(match.group(1)))
        match = _ARRAY.match(text)
        if match is not None:
            element = self._type(match.group(1), resolving)
            return _Type("array", element=element, count=int(match.group(2)))
        if text in resolving:
            raise _Unknown(text)
        if text in self.aliases:
            return self._type(self._key(self.aliases[text]), (*resolving, text))
        struct = self.structs.get(text)
        if struct is None:
            raise _Unknown(text)
        members = tuple(
            self._type(self._key(member[0]), (*resolving, text))
            for member in struct.members
        )
        if not members:
            raise _Unknown(text)
        made = _Type(
            "struct",
            name=text,
            members=members,
            alignment=struct.alignment,
            union=struct.union,
            pack=struct.pack,
            placements=tuple(_placement(member) for member in struct.members),
        )
        return self._union_words(made) if struct.union else made

    def _union_words(self, node):
        """A union as 32-bit words: one word, a vector of two or four, or an array of them.

        A vector is aligned to its bytes, as a union is whose size is its alignment. A union without an alignment of
        4, 8 or 16 bytes stays one, which :meth:`_check_modelled` refuses.
        """
        if self.structs[node.name].unmodelled:
            return node
        size, alignment, _leaves = _place(node, self.rules, frozenset())
        if alignment not in (4, 8, 16) or size % alignment:
            return node
        lanes = alignment // 4
        words = _Type("vector" if lanes > 1 else "scalar", size=4, lanes=lanes)
        if size == alignment:
            return words
        return _Type("array", element=words, count=size // alignment)

    def cuda_layout(self, text):
        """``((size, alignment), "")`` of CrossGL type ``text`` in the source's layout, or ``(None, reason)``.

        ``reason`` names a part of the type this module does not model, a struct layout attribute it does not
        model, or the dependence of the layout on the alignment of a four-component 64-bit vector.
        """
        try:
            node = self._type(self._key(text), ())
        except _Unknown:
            return None, f"its type {text} has no modelled {self.label} layout"
        for name in _struct_names(node):
            if self.structs[name].unmodelled:
                return (
                    None,
                    f"its type holds struct {name}, and {self.structs[name].unmodelled}",
                )
        size, alignment, _leaves = _place(node, self.rules, frozenset())
        if (
            self.rules == "cuda"
            and (size, alignment) != _place(node, "cuda32", frozenset())[:2]
        ):
            return None, (
                f"its {self.label} layout depends on the alignment of a four-component 64-bit vector, which is 16 "
                "bytes for double4 and 32 bytes for double4_32a"
            )
        return (size, alignment), ""

    def _refuse(self, context, reason):
        raise KernelBufferLayoutError(f"{context}: {reason}", target="cgl")

    def _check_modelled(self, context, node):
        for name in _struct_names(node):
            struct = self.structs[name]
            reason = struct.unmodelled
            if struct.union:
                reason = reason or "it is a union without whole words"
            if reason:
                self._refuse(context, f"its element holds struct {name}, and {reason}")
        source = _layout(node, self.rules)
        if self.rules == "cuda" and source != _layout(node, "cuda32"):
            self._refuse(
                context,
                f"the {self.label} layout of its element depends on the alignment of a four-component 64-bit "
                "vector, which is 16 bytes for double4 and 32 bytes for double4_32a",
            )
        return source

    def _decide(self, context, node):
        source = self._check_modelled(context, node)
        if node.name in self.argument_blocks:
            return self._decide_arguments(context, node, source)
        if node.form in ("scalar", "vector") and node.boolean:
            return None
        hlsl, std430 = _layout(node, "hlsl"), _layout(node, "std430")
        metal = _layout(node, "metal", self.packed_structs)
        if source == std430 and (
            self.rules in ("opencl", "rust") or hlsl == std430 == metal
        ):
            return None
        if source == hlsl:
            return HLSL_STRUCTURED
        if source == metal:
            return METAL
        packed = self.packed_structs | set(_struct_names(node))
        if source == _layout(node, "metal", packed):
            self.packed_structs.update(packed)
            return METAL
        reason = f"the {self.label} layout of its element matches neither the HLSL structured-buffer layout nor the "
        reason += "natural MSL layout of its CrossGL type"
        if any(self.declares_alignment(name) for name in _struct_names(node)):
            reason += ", which does not keep the declared alignment of its structs"
        elif any(self.structs[name].pack for name in _struct_names(node)):
            reason += ", which does not keep the packing of its structs"
        self._refuse(context, reason)

    def _decide_arguments(self, context, node, source):
        """The layout of a kernel's plain values: std140's, the default of a constant block, or MSL's."""
        natural = _layout(node, "metal", self.packed_structs)
        plain = not any(name in self.packed_structs for name in _struct_names(node))
        if plain and source[1] == _layout(node, "std140")[1] == natural[1]:
            return None
        packed = self.packed_structs | set(_struct_names(node))
        if source[1] != _layout(node, "metal", packed)[1]:
            self._refuse(
                context,
                f"no CrossGL constant block places them at the offsets that {self.label} gives them",
            )
        self.packed_structs.update(packed)
        return METAL

    def _confirm(self, context, node, layout):
        """``layout`` once every struct whose members are packed is known; refuses an element it no longer fits."""
        if layout == HLSL_STRUCTURED:
            return layout
        if not any(name in self.packed_structs for name in _struct_names(node)):
            return layout
        source = _layout(node, self.rules)
        if node.name in self.argument_blocks:
            return self._decide_arguments(context, node, source)
        if source == _layout(node, "metal", self.packed_structs):
            return METAL
        if source == _layout(node, "hlsl"):
            return HLSL_STRUCTURED
        self._refuse(
            context,
            f"the {self.label} layout of its element differs from the MSL layout its packed struct members give it",
        )


class EmittedBufferLayouts:
    """The struct members and kernel buffer parameters an importer emitted, marked once the program is rendered.

    The importer reports each struct (:meth:`struct`), each struct member line (:meth:`member`) and each kernel
    buffer parameter line (:meth:`buffer`) with its index in the output; :meth:`apply` then plans the layouts with
    :class:`KernelBufferLayouts` from the CrossGL types that were emitted, so the plan sees exactly the program the
    importer wrote, and marks those lines.
    """

    def __init__(self, label, rules="cuda"):
        self.label = label
        self.rules = rules
        self.structs = {}
        self.members = []  # (struct name, member type text, output index)
        self.buffers = []  # (context, element type text, output index)
        self.arguments = (
            []
        )  # (context, [(type text, output index), ...]) of each kernel
        self.aliases = {}

    def struct(self, name, attributes, union=False):
        self.structs.setdefault(name, ([], attributes, union))

    def member(
        self, struct_name, member_type, member_name, index, placement=_PLAIN_MEMBER
    ):
        entry = self.structs.get(struct_name)
        if entry is not None:
            entry[0].append((member_type, member_name, placement))
        self.members.append((struct_name, member_type, index))

    def alias(self, name, crossgl_type):
        self.aliases.setdefault(name, crossgl_type)

    def buffer(self, context, element_type, index):
        self.buffers.append((context, element_type, index))

    def kernel_arguments(self, context, arguments):
        """Report the ``(type text, output index)`` of each plain value that a kernel takes."""
        if arguments:
            self.arguments.append((context, arguments))

    def apply(self, output):
        """Mark the emitted lines of ``output`` in place; raises :class:`KernelBufferLayoutError` for a buffer
        whose element layout no CrossGL buffer layout reproduces."""
        held = self._held_pointers(output)
        if not self.buffers and not self.arguments and not held:
            return
        planner = KernelBufferLayouts(
            {
                name: (tuple(members), attributes, union)
                for name, (members, attributes, union) in self.structs.items()
            },
            self.aliases,
            self.label,
            self.rules,
        )
        pad_aligned_records(
            planner,
            [element for _context, element, _index in self.buffers + held]
            + [kind for _context, values in self.arguments for kind, _index in values],
            self.members,
            output,
        )
        blocks = self._argument_blocks(planner)
        planner.plan(
            [(context, element) for context, element, _index in self.buffers + held]
            + [(context, name) for name, (context, _arguments) in blocks.items()]
        )
        for name, (_context, arguments) in blocks.items():
            if planner.layout(name) is None:
                continue
            for value_type, index in arguments:
                packed = "@packed " if planner.packed_member(name, value_type) else ""
                line = output[index]
                body = line.lstrip()
                indent = line[: len(line) - len(body)]
                output[index] = f"{indent}@buffer_layout({METAL}) {packed}{body}"
        for _context, element, index in self.buffers:
            layout = planner.layout(element)
            if layout:
                output[index] = output[index].replace(
                    "var<storage", f"@buffer_layout({layout}) var<storage", 1
                )
        for _context, element, index in held:
            layout = planner.layout(element)
            if layout:
                line = output[index]
                body = line.lstrip()
                indent = line[: len(line) - len(body)]
                output[index] = f"{indent}@buffer_layout({layout}) {body}"
        for struct_name, member_type, index in self.members:
            if planner.packed_member(struct_name, member_type):
                line = output[index]
                body = line.lstrip()
                output[index] = f"{line[: len(line) - len(body)]}@packed {body}"

    def _held_pointers(self, output):
        """``(context, element type, output index)`` of each pointer in the structures that the host fills.

        Those are the plain values of a kernel and the uniforms. The memory behind such a pointer is a buffer too.
        """
        pending = [
            kind for _context, values in self.arguments for kind, _index in values
        ]
        pending += [match.group(1) for match in map(_UNIFORM.search, output) if match]
        held, seen = [], set()
        while pending:
            name = re.sub(r"\s+", "", pending.pop())
            if name in self.aliases:
                pending.append(self.aliases[name])
            if name in seen or name not in self.structs:
                continue
            seen.add(name)
            for struct_name, kind, index in self.members:
                pointer = _POINTER.fullmatch(kind.strip())
                if struct_name == name and pointer is not None:
                    context = f"the {self.label} pointer '{output[index].strip()}' of struct {name}"
                    held.append((context, pointer.group(1), index))
                elif struct_name == name:
                    pending.append(kind)
        return held

    def _argument_blocks(self, planner):
        """``{name: (context, arguments)}`` of the structures that stand for the plain values of each kernel."""
        blocks = {}
        for number, (context, arguments) in enumerate(self.arguments):
            arguments = [
                (value_type, index)
                for value_type, index in arguments
                if planner.models(value_type)
            ]
            if not arguments:
                continue
            name = (
                f"{number}_arguments"  # No structure of a program has a name like this.
            )
            planner.structs[name] = _Struct(
                tuple((value_type, "") for value_type, _index in arguments)
            )
            blocks[name] = (context, arguments)
        planner.argument_blocks = frozenset(blocks)
        planner.pointer_owners |= {(name,) for name in blocks}
        return blocks
