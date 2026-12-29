"""The CrossGL buffer layout that reproduces the bytes of a Metal buffer element.

A ``device`` or ``constant`` buffer of MSL holds its elements in their natural layout: ``float2`` is 8-byte and
``float3`` and ``float4`` 16-byte sized and aligned, a matrix is an array of such columns, a struct aligns each
member to its own alignment and rounds its size to the widest, and ``bool`` takes one byte (MSL 3.2 section 2.2 and
table 2.4). The packed vector types are storage forms of the vector types with scalar alignment and no padding
(MSL 3.2 section 2.2.3), and CrossGL spells ``packed_float3`` as ``vec3``. A struct's ``alignas`` raises its
alignment and rounds its size (see :mod:`.alignment_specifiers`); CrossGL keeps it as ``@metal_alignas(N)``, which
only the MSL rules read.

The HLSL structured-buffer rules lay out every 32-bit scalar and vector at four-byte alignment with no padding
(D3D11.3 functional specification section 5.3.7), and GLSL's std430 rules size ``vec3`` 12 bytes with 16-byte
alignment (GLSL 4.60 section 7.6.2.2), so ``device float3*`` has a 16-byte stride against HLSL's 12 and
``struct { float3 a; float b; }`` takes 32 bytes against 16 for both. An importer that kept the CrossGL type alone
had the other targets read and write the buffer at other offsets than the host that filled it.
:meth:`MetalBufferLayoutImport.metal_buffer_element_layout` computes the Metal layout of an element type from its
source spelling and compares it with the HLSL structured, std430 and natural MSL layouts of its CrossGL type:

* an element laid out alike by all three keeps CrossGL's default (``None``), and so does a lone ``bool`` scalar or
  vector, whose one-byte storage the host binding contract reports;
* a packed element without matrices whose Metal layout is the HLSL structured layout is marked
  ``hlsl_structured``, which every target reproduces (the Metal generator with packed storage, OpenGL and SPIR-V
  with a buffer of 32-bit words);
* an element whose Metal layout is the natural MSL layout of its CrossGL type, where the packed vector members of
  its structs are ``@ packed`` members, is marked ``metal``, which the Metal generator keeps and HLSL, OpenGL and
  SPIR-V reproduce with a buffer of 32-bit words where their rules differ;
* any other packed element (an array of packed vectors that is not a struct member) is refused, because no
  CrossGL buffer layout reproduces it.

A ``constant T&`` stage-entry parameter whose ``T`` has a member at another byte under std140 or HLSL constant
packing than under MSL is marked ``metal`` by :meth:`MetalBufferLayoutImport.metal_constant_reference_layout`, so the
other targets bind it as a constant buffer in MSL's layout. A ``float`` after a ``float3`` is at byte 16 in MSL and at
12 in both of them, and neither has a packed vector. Other constant references are laid out alike everywhere. A
project translation marks only the packed ones, since its reflection reports the target's own layout to the host.
Where only a structure of CUDA or HIP places a member elsewhere, such as a ``float3`` after a ``float2`` or a
``float3x3``, the parameter is marked ``@host_layout(metal)`` instead, which the other targets drop
(:mod:`crosstl.translator.semantics.constant_reference_buffers`).

A struct member stored as a packed vector keeps that storage: :meth:`MetalBufferLayoutImport.metal_packed_member`
finds the members CrossGL spells ``@ packed vec3`` (see :mod:`crosstl.translator.codegen.buffer_member_layout`), so
the Metal generator declares ``packed_float3`` again and the block planners place the member at its MSL offset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from ...translator.codegen.array_utils import evaluate_literal_int_expression
from .MetalAst import VariableNode
from .type_layout import metal_type_layout

__all__ = ["HLSL_STRUCTURED", "METAL", "MetalBufferLayoutImport"]

HLSL_STRUCTURED = "hlsl_structured"
METAL = "metal"

_NAMESPACE = r"(?:(?:metal|simd)::)?"
_PACKED = re.compile(rf"^{_NAMESPACE}packed_([a-z0-9_]+?)([234])$")
_MATRIX = re.compile(rf"^{_NAMESPACE}([a-z]+)([234])x([234])$")
_VECTOR = re.compile(rf"^{_NAMESPACE}([a-z_]+?)([234])$")
_GENERIC_VECTOR = re.compile(
    r"^(?:metal::)?vec\s*<\s*([A-Za-z_:][A-Za-z0-9_:]*)\s*,\s*([234])\s*>$"
)
_POINTEE_QUALIFIER = re.compile(r"\b(?:device|constant|const|volatile)\b\s*")
_ARRAY = re.compile(
    r"^(?:(?:::\s*)?metal\s*::\s*)?array\s*<\s*(.+)\s*,\s*([^,<>]+?)\s*>$"
)


class _Unknown(Exception):
    """The element type has a part this module does not model."""


class _UnfoldedAlignment(_Unknown):
    """A struct of the element type has an ``alignas`` that does not fold to a power of two."""


@dataclass(frozen=True)
class _Type:
    form: str  # scalar, vector, matrix, array or struct
    scalar: str = ""
    size: int = 0  # bytes per scalar
    lanes: int = 1  # components of a vector, rows of a matrix
    columns: int = 0
    packed: bool = False
    element: _Type | None = None
    count: int = 0
    members: tuple = ()
    # A struct's ``alignas`` alignment (0 for none), which only MSL lays out: the CrossGL struct carries it as
    # ``@metal_alignas(N)``, which the other targets' own rules do not read.
    alignment: int = 0


def _round(value, alignment):
    return -(-value // alignment) * alignment


def _vector(size, lanes, packed, rules):
    offsets = tuple(size * lane for lane in range(lanes))
    if rules in ("hlsl", "cbuffer") or lanes == 1 or packed and rules == "metal":
        return size * lanes, size, offsets
    if rules == "cuda" and lanes == 3:
        return size * lanes, size, offsets
    if rules in ("metal", "cuda"):
        extent = size * (4 if lanes == 3 else lanes)
        return extent, extent, offsets
    return size * lanes, size * (2 if lanes == 2 else 4), offsets


def _place(node, rules):
    """``(size, alignment, offsets)`` of ``node`` under ``rules``; ``offsets`` lists every scalar component.

    Matrices are columns of ``lanes`` rows, the column-major storage CrossGL gives every target. ``std140`` and
    ``cbuffer`` (HLSL constant packing) start every matrix, array element and struct at a multiple of 16 bytes. The
    size of such a value under ``cbuffer`` leaves out the padding at its end, which the next member may use.
    """
    registers = 16 if rules in ("std140", "cbuffer") else 1
    size = 4 if node.scalar == "bool" and rules != "metal" else node.size
    if node.form == "scalar":
        return size, size, (0,)
    if node.form == "vector":
        return _vector(size, node.lanes, node.packed, rules)
    if node.form == "matrix":
        column, alignment, offsets = _vector(size, node.lanes, False, rules)
        alignment = _round(alignment, registers)
        stride = _round(column, alignment)
        return (
            stride * node.columns - (stride - column if rules == "cbuffer" else 0),
            alignment,
            tuple(
                index * stride + offset
                for index in range(node.columns)
                for offset in offsets
            ),
        )
    if node.form == "array":
        element_size, alignment, element_offsets = _place(node.element, rules)
        alignment = _round(alignment, registers)
        stride = _round(element_size, alignment)
        offsets = tuple(
            index * stride + offset
            for index in range(node.count)
            for offset in element_offsets
        )
        padding = stride - element_size if rules == "cbuffer" else 0
        return stride * node.count - padding, alignment, offsets
    if node.form == "struct":
        offset, alignment, offsets = 0, 1, []
        for member in node.members:
            member_size, member_alignment, member_offsets = _place(member, rules)
            offset = _round(offset, member_alignment)
            if rules == "cbuffer" and offset % 16 + member_size > 16:
                offset = _round(offset, 16)  # a vector does not straddle a register
            offsets.extend(offset + inner for inner in member_offsets)
            offset += member_size
            alignment = max(alignment, member_alignment)
        if rules == "metal":
            alignment = max(alignment, node.alignment)
        alignment = _round(alignment, registers)
        size = offset if rules == "cbuffer" else _round(offset, alignment)
        return size, alignment, tuple(offsets)
    raise _Unknown(node.form)


def _layout(node, rules):
    size, alignment, offsets = _place(node, rules)
    return _round(size, alignment), offsets


def _crossgl(node):
    """``node`` as CrossGL keeps it: a struct member keeps its packed storage (``@ packed``), and a packed vector
    that is no struct member's own type (the buffer element itself, or an element of a nested array) is a vector.
    """
    if node.form == "struct":
        return replace(node, members=tuple(_member(member) for member in node.members))
    return replace(
        node,
        packed=False,
        element=None if node.element is None else _crossgl(node.element),
    )


def _plain(node):
    """``node`` with every packed vector replaced by its vector type."""
    return replace(
        node,
        packed=False,
        element=None if node.element is None else _plain(node.element),
        members=tuple(_plain(member) for member in node.members),
    )


def _member(node):
    if node.form == "vector":
        return node
    if node.form == "array" and node.element.form == "vector":
        return node
    return _crossgl(node)


def _walk(node):
    yield node
    if node.element is not None:
        yield from _walk(node.element)
    for member in node.members:
        yield from _walk(member)


class MetalBufferLayoutImport:
    """Mixin for :class:`MetalToCrossGLConverter`: the ``@buffer_layout`` a Metal buffer element needs."""

    def metal_buffer_element_layout(self, element_type, context, refuse=None):
        """``"hlsl_structured"``, ``"metal"`` or ``None`` for ``element_type``; records a refusal when no layout
        fits."""
        refuse = refuse or self.refuse_import
        try:
            node = self.metal_layout_type(str(element_type), ())
        except _UnfoldedAlignment as error:
            refuse(
                f"{context}: the alignas alignment of struct {error} in element type {element_type} is not a "
                "constant power of two, so its Metal layout cannot be determined"
            )
            return None
        except _Unknown:
            if "packed_" in str(element_type):
                refuse(
                    f"{context}: the layout of the packed element type {element_type} cannot be determined"
                )
            return None
        if node.form in ("scalar", "vector") and node.scalar == "bool":
            return None
        parts = list(_walk(node))
        packed = any(part.packed for part in parts)
        matrix = any(part.form == "matrix" for part in parts)
        metal = _layout(node, "metal")
        # Packed members that move other members must be placed by a declared layout on every target.
        packed_moves = packed and metal != _layout(_plain(node), "metal")
        if (
            metal == _layout(node, "hlsl") == _layout(node, "std430")
            and not packed_moves
        ):
            return None
        if packed and not matrix and metal == _layout(node, "hlsl"):
            return HLSL_STRUCTURED
        if metal == _layout(_crossgl(node), "metal"):
            return METAL
        refuse(
            f"{context}: the Metal layout of {element_type} matches neither the HLSL structured-buffer layout nor "
            "the natural MSL layout of its CrossGL type, whose packed vectors are struct members"
        )
        return None

    def metal_constant_reference_layout(self, parameter, context):
        """``"metal"`` for a ``constant T&`` stage-entry parameter whose struct ``T`` has a member that std140 or HLSL
        constant packing puts at another byte than MSL, else ``None``.

        The other targets bind a constant reference as a std140 block or an HLSL constant buffer. The host wrote one
        ``T`` in MSL's layout, so only the member offsets count, not the padding after the last member. A project
        reports the target's layout to the host instead (``keep_target_constant_layouts``), and there only packed
        members need the mark.
        """
        qualifiers = set(self.effective_declaration_qualifiers(parameter))
        if "constant" not in qualifiers:
            return None
        raw = str(self.resolve_type_alias(getattr(parameter, "vtype", None)) or "")
        raw = raw.strip()
        if raw.count("&") != 1 or not raw.endswith("&") or "*" in raw:
            return None
        element = self.metal_reference_array_element(parameter, raw)
        if element is not None:
            # The elements are those of the buffer ``constant T*``.
            return self.metal_buffer_element_layout(element, context)
        try:
            node = self.metal_layout_type(raw[:-1].strip(), ())
        except _Unknown:
            if "packed_" in raw:
                self.refuse_import(
                    f"{context}: the layout of the packed constant type {raw[:-1].strip()} cannot be determined"
                )
            return None
        if node.form != "struct":
            return None
        metal = _layout(node, "metal")
        # Neither rule set has a packed vector, so packed members that move other members always need the mark.
        if metal == _layout(_plain(node), "metal") and (
            self.keep_target_constant_layouts
            or metal[1] == _layout(node, "std140")[1] == _layout(node, "cbuffer")[1]
        ):
            return None
        if metal == _layout(_crossgl(node), "metal"):
            return METAL
        self.refuse_import(
            f"{context}: the Metal layout of {raw[:-1].strip()} holds packed vectors that are not struct members "
            "or arrays of them, which CrossGL cannot mark packed"
        )
        return None

    def metal_reference_array_element(self, parameter, reference):
        """The element of ``constant T (&p)[N]`` or ``constant array<T, N>& p``, else ``None``.

        :mod:`.reference_arrays` makes pointers of the ones that a program only reads elements of.
        """
        element = str(self.resolve_type_alias(reference[:-1].strip()) or "")
        sizes = list(getattr(parameter, "array_sizes", None) or [])
        if not sizes:
            array = _ARRAY.match(element)
            return self.resolve_type_alias(array.group(1).strip()) if array else None
        for size in reversed(sizes[1:]):
            text = size if isinstance(size, str) else self.format_array_extent(size)
            element = f"array<{element}, {text}>"
        return element

    def metal_reference_moves_in_cuda(self, parameter):
        """Whether CUDA places a member of the ``T`` of a ``constant T&`` stage-entry parameter elsewhere than MSL.

        Three-component vectors and the columns of such matrices are aligned to their component there. A project
        reports that layout to the host.
        """
        qualifiers = set(self.effective_declaration_qualifiers(parameter))
        if "constant" not in qualifiers or self.keep_target_constant_layouts:
            return False
        raw = str(self.resolve_type_alias(getattr(parameter, "vtype", None)) or "")
        raw = raw.strip()
        if raw.count("&") != 1 or not raw.endswith("&") or "*" in raw:
            return False
        try:
            node = self.metal_layout_type(raw[:-1].strip(), ())
        except _Unknown:
            return False
        return (
            node.form == "struct"
            and _layout(node, "metal")[1] != _layout(node, "cuda")[1]
        )

    def metal_device_reference_layout(self, parameter, context):
        """The layout of a ``device T&`` stage-entry parameter, the one ``T`` of a buffer, or ``None``.

        It is the layout of the buffer ``device T*`` (:meth:`metal_buffer_element_layout`). A scalar or a vector is at
        byte 0 in every layout and needs no mark.
        """
        if "device" not in self.effective_declaration_qualifiers(parameter):
            return None
        raw = str(self.resolve_type_alias(getattr(parameter, "vtype", None)) or "")
        raw = raw.strip()
        if raw.count("&") != 1 or not raw.endswith("&") or "*" in raw:
            return None
        array_element = self.metal_reference_array_element(parameter, raw)
        if array_element is not None:
            return self.metal_buffer_element_layout(array_element, context)
        element = str(self.resolve_type_alias(raw[:-1].strip()))
        try:
            form = self.metal_layout_type(element, ()).form
        except (_Unknown, _UnfoldedAlignment):
            form = None
        if form in ("scalar", "vector"):
            return None
        return self.metal_buffer_element_layout(element, context)

    def metal_packed_member(self, member):
        """Whether a struct member is stored as an MSL packed vector (``packed_float3``) or a one-dimensional array
        of them, the members CrossGL marks ``@ packed``; a deeper array of packed vectors is a plain array there,
        and the layout checks refuse it where its layout matters."""
        if not isinstance(member, VariableNode):
            return False
        text = str(self.resolve_type_alias(getattr(member, "vtype", None)) or "")
        text = re.sub(r"^(?:(?:const|volatile)\s+)+", "", text.strip()).strip()
        depth = len(getattr(member, "array_sizes", None) or [])
        while True:
            array = _ARRAY.match(text)
            if array is None:
                break
            depth += 1
            text = str(self.resolve_type_alias(array.group(1).strip()) or "").strip()
        return depth <= 1 and bool(_PACKED.match(text))

    def metal_device_pointer_element_type(self, parameter):
        """The element type of a ``device`` or ``constant`` pointer parameter of a helper function, or ``None``.

        A helper that takes a buffer pointer reads and writes the caller's buffer, so its element layout is the
        buffer's (MSL 3.2 section 4.2): the parameter gets the same ``@buffer_layout`` as a buffer parameter of a
        kernel.
        """
        qualifiers = set(self.effective_declaration_qualifiers(parameter))
        if not qualifiers & {"device", "constant"}:
            return None
        raw = str(self.resolve_type_alias(getattr(parameter, "vtype", None)) or "")
        raw = raw.strip()
        if raw.count("*") != 1 or "&" in raw:
            return None
        element = self.pointer_element_type(raw)
        return self.resolve_type_alias(element) if element else None

    def metal_pointer_member_layout(self, member):
        """The ``@buffer_layout`` of the buffer that a ``device`` or ``constant`` pointer or reference member names.

        Such a member makes its struct an argument buffer. Targets that hold no pointer in a buffer bind what it
        points to as a buffer of its own, whose elements are where the Metal host wrote them. An element that no
        layout describes has no mark, since Metal output needs none. A reference names the first element, so only
        a structure or an array needs the mark.
        """
        text = str(self.resolve_type_alias(getattr(member, "vtype", None)) or "")
        if text.count("&") == 1 and "*" not in text:
            return self.metal_reference_member_layout(member, text)
        if "*" not in text:
            return None
        array = _ARRAY.match(text.strip())
        while array is not None:
            text = str(self.resolve_type_alias(array.group(1).strip()) or "")
            array = _ARRAY.match(text.strip())
        qualifiers = {*self.effective_declaration_qualifiers(member), *text.split()}
        if not qualifiers & {"device", "constant"} or text.count("*") != 1:
            return None
        element = self.pointer_element_type(_POINTEE_QUALIFIER.sub("", text))
        if not element:
            return None
        return self.metal_buffer_element_layout(
            self.resolve_type_alias(element),
            f"pointer member {member.name}",
            refuse=lambda reason: None,
        )

    def metal_reference_member_layout(self, member, text):
        qualifiers = {*self.effective_declaration_qualifiers(member), *text.split()}
        element = _POINTEE_QUALIFIER.sub("", text.replace("&", "")).strip()
        element = str(self.resolve_type_alias(element) or "")
        if not element or not qualifiers & {"device", "constant"}:
            return None
        try:
            if self.metal_layout_type(element, ()).form in ("scalar", "vector"):
                return None
        except (_Unknown, _UnfoldedAlignment):
            return None
        return self.metal_buffer_element_layout(
            element, f"reference member {member.name}", refuse=lambda reason: None
        )

    def metal_type_has_layout(self, type_text):
        """Whether the bytes of a value of a type in a buffer are known, which those of a texture are not."""
        try:
            self.metal_layout_type(type_text, ())
        except (_Unknown, _UnfoldedAlignment):
            return False
        return True

    def metal_layout_type(self, type_text, resolving):
        text = self.resolve_type_alias(type_text.strip())
        text = re.sub(r"^(?:(?:const|volatile)\s+)+", "", str(text)).strip()
        # An atomic object has the size and alignment of its value (MSL section 6.15.2).
        text = self.atomic_element_type(text.removeprefix("metal::")) or text
        generic = _GENERIC_VECTOR.match(text)
        if generic:
            text = f"{generic.group(1).split('::')[-1]}{generic.group(2)}"
        packed = _PACKED.match(text)
        if packed:
            return self.metal_layout_vector(packed.group(1), int(packed.group(2)), True)
        matrix = _MATRIX.match(text)
        if matrix and self.metal_layout_scalar_size(matrix.group(1)):
            return _Type(
                "matrix",
                scalar=matrix.group(1),
                size=self.metal_layout_scalar_size(matrix.group(1)),
                lanes=int(matrix.group(3)),
                columns=int(matrix.group(2)),
            )
        scalar_size = self.metal_layout_scalar_size(text)
        if scalar_size:
            return _Type("scalar", scalar=text.split("::")[-1], size=scalar_size)
        vector = _VECTOR.match(text)
        if vector and self.metal_layout_scalar_size(vector.group(1)):
            return self.metal_layout_vector(
                vector.group(1), int(vector.group(2)), False
            )
        array = _ARRAY.match(text)
        if array:
            count = self.metal_layout_extent(array.group(2))
            element = self.metal_layout_type(array.group(1), resolving)
            return _Type("array", element=element, count=count)
        storage = self.metal_enum_storage_type(text)
        if storage is not None:
            # An enumeration takes the bytes of its underlying type.
            scalar_size = self.metal_layout_scalar_size(storage)
            if not scalar_size:
                raise _Unknown(text)
            return _Type("scalar", scalar=storage.split("::")[-1], size=scalar_size)
        return self.metal_layout_struct(text, resolving)

    def metal_layout_vector(self, scalar, lanes, packed):
        size = self.metal_layout_scalar_size(scalar)
        if not size:
            raise _Unknown(scalar)
        return _Type("vector", scalar=scalar, size=size, lanes=lanes, packed=packed)

    @staticmethod
    def metal_layout_scalar_size(name):
        if not re.fullmatch(
            r"(?:metal::)?[a-z][a-z_]*(?:8|16|32|64)?(?:_t)?", str(name)
        ):
            return 0
        layout = metal_type_layout(str(name).split("::")[-1])
        return layout[0] if layout is not None and layout[0] == layout[1] else 0

    def metal_layout_extent(self, expression):
        if isinstance(expression, str):
            extent = self.evaluate_concrete_array_extent(expression)
        else:
            extent = evaluate_literal_int_expression(
                expression, self.visible_global_integral_constant_bindings()
            )
        if not isinstance(extent, int) or extent <= 0:
            raise _Unknown(expression)
        return extent

    def metal_layout_struct(self, text, resolving):
        name = self.normalized_metal_type(text)
        struct = self.struct_declarations.get(name)
        if (
            struct is None
            or name in resolving
            or name in self.ambiguous_struct_names
            or any(
                getattr(struct, attribute, None)
                for attribute in (
                    "attributes",
                    "template_parameters",
                    "generics",
                    "bases",
                    "base_classes",
                    "base_types",
                )
            )
        ):
            raise _Unknown(text)
        if getattr(struct, "aggregate_kind", None) == "union":
            return self.metal_layout_union(name)
        alignment = self.metal_alignment_specifier_value(
            getattr(struct, "alignas", None)
        )
        if alignment is None:
            raise _UnfoldedAlignment(name)
        members = []
        for member in getattr(struct, "members", None) or []:
            if not isinstance(member, VariableNode):
                continue
            qualifiers = {
                str(q).lower() for q in getattr(member, "qualifiers", None) or []
            }
            if "static" in qualifiers:
                continue
            member_type = str(getattr(member, "vtype", "") or "")
            suffix = str(getattr(member, "declarator_type_suffix", "") or "")
            if (
                not member_type
                or getattr(member, "alignas", None)
                or getattr(member, "bitfield_width", None) is not None
                or any(mark in member_type + suffix for mark in "*&")
            ):
                raise _Unknown(member_type)
            node = self.metal_layout_type(
                str(self.metal_nested_member_type(name, member_type)),
                (*resolving, name),
            )
            for extent in reversed(getattr(member, "array_sizes", None) or []):
                node = _Type(
                    "array", element=node, count=self.metal_layout_extent(extent)
                )
            members.append(node)
        if not members:
            raise _Unknown(text)
        return _Type("struct", members=tuple(members), alignment=alignment)

    def metal_layout_union(self, name):
        """A union as the 32-bit words the other targets store it in: one word, or a vector of two or four.

        MSL sizes and aligns such a vector to its bytes, as it does a union whose size is its alignment. No other
        union has a word form (:mod:`crosstl.translator.codegen.union_layout`).
        """
        layout = self.metal_concrete_type_layout(name)
        if layout is None or layout[0] not in (4, 8, 16) or layout[0] != layout[1]:
            raise _Unknown(name)
        if layout[0] == 4:
            return _Type("scalar", scalar="uint", size=4)
        return _Type("vector", scalar="uint", size=4, lanes=layout[0] // 4)
