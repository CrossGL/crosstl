"""Constant-buffer members placed by ``@offset`` or ``@align`` on targets that would drop the placement.

A member of a constant block, or of the struct a ``ConstantBuffer<T>`` holds, may fix its own byte offset with
``@ offset(N)`` and its alignment with ``@ align(N)`` (:mod:`..codegen.buffer_member_layout`). SPIR-V and HLSL output
reproduce those placements in push-constant blocks, and every generator does in a block whose declared layout it
plans. Two generators wrote other declarations silently:

* Metal declares a constant block, or the ``T`` of a ``ConstantBuffer<T>``, as a plain MSL struct in its natural
  layout (MSL 3.2 section 2.2) unless the block declares a layout it plans (``hlsl_cbuffer``, ``std140``, ``std430``
  or ``scalar``) or is a push-constant block, which it plans with the push-constant layout.
  ``float scale; vec3 v @offset(32);`` then read ``v`` at byte 16.
* Slang writes the ``[[vk::offset(N)]]`` of a push-constant ``cbuffer`` member, and of an ``@ offset(N)`` member of
  the struct a push-constant ``ConstantBuffer<T>`` holds (:mod:`..codegen.slang_push_constant_structs`); slangc
  moves such an offset to the member's std430 alignment when ``N`` is not a multiple of it, and Slang writes no
  ``@ align(N)`` of a push-constant ``T``'s members.

HLSL and GLSL output declare a struct once, by their own rules, so they read a constant block whose structs carry
placements that move a scalar from its 16-byte registers (:mod:`..codegen.glsl_hlsl_cbuffer`,
:mod:`..codegen.hlsl_glsl_block_registers`); they place a push-constant block's own members only, not those of a
struct it holds. Every target but SPIR-V declared the ``T`` of an array of ``ConstantBuffer<T>`` without its
placements; GLSL output, except GLSL ES, now states them as ``layout(offset = N)``. For the other targets
:func:`refuse_unplaced_member_offsets` raises :class:`MemberPlacementError` when the declared placements put any
scalar somewhere other than the target's own rules would. Placements that agree with them, such as the offsets an
importer writes for every member, are accepted.

SPIR-V output decorates every struct type's members with their ``Offset`` (SPIR-V 1.6 section 2.16.2), so it places
the members of a block, of the structs it holds at any depth and of the ``T`` of a ``ConstantBuffer<T>`` or an array
of them at the bytes they declare (:mod:`..codegen.spirv_placed_blocks`), and refuses a placement its layout rules
reject with its own typed diagnostic.

In storage, SPIR-V output writes the ``@ offset(N)`` of a member under std430 rules, and no other generator reproduces
a placement: every one declares the element struct of a storage buffer (``StructuredBuffer<S>``, ``buffer S* b``, a
``device S*`` parameter) and the struct of a buffer block (``S b @glsl_buffer_block(std430)``) by the buffer's rules
alone, so HLSL ``[[vk::offset(16)]]`` on a structured-buffer member, or GLSL ``layout(offset = 16)`` in a buffer block,
was read 12 bytes early. For every target but CrossGL, :func:`refuse_unplaced_member_offsets` raises
:class:`MemberPlacementError` when a storage struct's placements, at any depth, move a scalar of one element, or of the
element after it, from where the target puts it: by its ``@ buffer_layout``, else its ``@ glsl_buffer_block`` layout,
else std430 (ADR 0005), and for SPIR-V by the std430 offsets its members declare. An HLSL structured
buffer aligns every value to its scalar and packs arrays and structs without padding (D3D11.3 functional
specification section 5.3.7), which are the scalar block layout's rules (GL_EXT_scalar_block_layout), so its
placements are measured under those.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.buffer_member_layout import (
    member_explicit_offset,
    member_has_explicit_placement,
    member_is_row_major,
)
from ..codegen.glsl_block_layout import (
    GLSL_BLOCK_LAYOUTS,
    METAL_LAYOUT,
    SCALAR_BLOCK_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
    block_alignment,
    block_struct_placements,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    layout_struct_placements,
    member_explicit_alignment,
)
from ..codegen.glsl_hlsl_cbuffer import layout_scalar_offsets
from ..codegen.hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HLSL_STRUCTURED_LAYOUT,
    HlslLayoutError,
    array_type,
    struct_type,
)
from ..codegen.push_constant_blocks import is_push_constant
from ..codegen.slang_hlsl_cbuffer_layout import slang_placed_packoffsets
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .buffer_references import is_buffer_reference
from .constant_buffer_layouts import TARGET_LAYOUTS
from .constant_buffers import constant_buffer_element
from .hub_types import iter_functions, iter_structs

__all__ = [
    "ConstantBufferArrayLayoutError",
    "MemberPlacementError",
    "block_array_member_offsets",
    "refuse_unplaced_member_offsets",
    "refuse_unplaced_storage_member_offsets",
]

METAL_TARGETS = frozenset({"metal"})
SLANG_TARGETS = frozenset({"slang"})
# Targets whose block members can state their byte offset (GLSL 4.40; not GLSL ES).
OFFSET_QUALIFIER_TARGETS = frozenset({"opengl", "glsl"})
SPIRV_TARGETS = frozenset({"vulkan", "spirv"})
# Declared layouts the Metal generator plans, placing explicit offsets with padding and packed storage.
METAL_PLANNED_LAYOUTS = frozenset({HLSL_CBUFFER_LAYOUT, *GLSL_BLOCK_LAYOUTS})
# Targets that keep every member placement as written.
KEEPING_TARGETS = frozenset({"cgl", "crossgl"})
_STRUCTURED_BUFFERS = frozenset(
    {
        "StructuredBuffer",
        "RWStructuredBuffer",
        "AppendStructuredBuffer",
        "ConsumeStructuredBuffer",
        "RasterizerOrderedStructuredBuffer",
    }
)


class MemberPlacementError(TranslationDiagnostic):
    """A constant-buffer member placement the target's declaration would not reproduce."""

    code = f"{CODE_PREFIX}member-placement-unsupported"


class ConstantBufferArrayLayoutError(TranslationDiagnostic):
    """An array of ``ConstantBuffer<T>`` whose element bytes the target's declaration of ``T`` would move."""

    code = f"{CODE_PREFIX}constant-buffer-array-layout-unsupported"


class _Structs:
    def __init__(self, program, *, slang_pointers=False):
        self._collect(iter_structs(program), slang_pointers=slang_pointers)

    @classmethod
    def of(cls, struct_nodes):
        structs = cls.__new__(cls)
        structs._collect(struct_nodes)
        return structs

    def _collect(self, struct_nodes, *, slang_pointers=False):
        self.slang_pointers = slang_pointers
        self.structs = {}
        self.references = set()  # a member of these types holds an address
        for struct in struct_nodes:
            name = getattr(struct, "name", None)
            if is_buffer_reference(struct):
                self.references.add(name)
                continue
            if getattr(struct, "members", None) is None:
                # An enumeration: its values are scalars.
                continue
            if isinstance(name, str) and not getattr(struct, "is_cbuffer", False):
                self.structs.setdefault(name, struct)

    def member_layout_type(self, declared):
        """A native Slang device pointer occupies eight bytes. Keep the type in the declaration."""
        if self.slang_pointers:
            if isinstance(declared, A.PointerType) and not declared.address_space:
                return A.PrimitiveType("uint64_t")
            if isinstance(declared, A.ArrayType):
                element = self.member_layout_type(declared.element_type)
                if element is not declared.element_type:
                    return A.ArrayType(element, declared.size)
        if _struct_name(declared) in self.references:
            return A.PrimitiveType("uint64_t")
        return declared

    def tuples(self, members, placed):
        """The members to lay out, with every placement (``True``), offsets alone (``"offset"``) or none."""
        return [
            (
                member.name,
                self.member_layout_type(member.member_type),
                member_is_row_major(member),
                member_explicit_offset(member) if placed else None,
                member_explicit_alignment(member) if placed is True else None,
            )
            for member in members
            if isinstance(member, A.StructMemberNode)
        ]

    def members(self, name, placed):
        struct = self.structs.get(name)
        if struct is None:
            return None
        return self.tuples(getattr(struct, "members", None) or [], placed)

    def holds_placements(self, members, stack=()):
        for member in members or []:
            if not isinstance(member, A.StructMemberNode):
                continue
            if member_has_explicit_placement(member):
                return True
            inner = _struct_name(member.member_type)
            if inner is not None and inner not in stack and inner in self.structs:
                if self.holds_placements(self.structs[inner].members, (*stack, inner)):
                    return True
        return False

    def layout_type(self, name, members, placed):
        return crossgl_struct_layout_type(
            name,
            self.tuples(members, placed),
            lambda inner: self.members(inner, placed),
            (name,),
        )

    def placements_move(self, name, members, layout):
        """Whether the explicit placements of ``members`` put a scalar where ``layout`` alone would not."""
        try:
            placed = layout_scalar_offsets(
                self.layout_type(name, members, True), layout
            )
            plain = layout_scalar_offsets(
                self.layout_type(name, members, False), layout
            )
        except HlslLayoutError:
            return True
        return placed != plain

    def storage_placements_move(self, name, members, layout, block, written=False):
        """Whether the placements in a storage struct put a scalar where the target would not.

        The target places members by ``layout`` and the placements it writes: none, or ``"offset"``.

        An element of a buffer is compared with the element after it, so a placement that changes the stride
        counts; a buffer block's struct is one value. A trailing runtime-sized array is measured by its first
        element.
        """
        try:
            offsets = []
            for placed in (True, written):
                value = crossgl_struct_layout_type(
                    name,
                    [
                        (item[0], _sized(item[1]), *item[2:])
                        for item in self.tuples(members, placed)
                    ],
                    lambda inner, placed=placed: self.members(inner, placed),
                    (name,),
                )
                if not block:
                    value = array_type(value, 2)
                offsets.append(layout_scalar_offsets(value, layout))
        except HlslLayoutError:
            return True
        return offsets[0] != offsets[1]

    def nested_placements_move(self, name, members, layout):
        """Whether placements inside the structs ``members`` hold put a scalar where ``layout`` alone would not.

        The block's own member placements are kept on both sides; the targets that call this place those.
        """
        top = self.tuples(members, True)
        try:
            placed = layout_scalar_offsets(
                crossgl_struct_layout_type(
                    name, top, lambda inner: self.members(inner, True), (name,)
                ),
                layout,
            )
            plain = layout_scalar_offsets(
                crossgl_struct_layout_type(
                    name, top, lambda inner: self.members(inner, False), (name,)
                ),
                layout,
            )
        except HlslLayoutError:
            return True
        return placed != plain


def _check_nested_placements(
    structs, program, target, native, push_constants_only=False
):
    """Refuse a constant block whose members' structs carry placements that move a scalar under the block's layout.

    HLSL and GLSL output place a block's own members (``packoffset`` and ``layout(offset)``), but declare the
    structs it holds once, by the layout's rules alone: GLSL ``layout(offset)`` and HLSL ``packoffset`` apply to
    block members only (GLSL 4.60 section 4.4.5). Both read any other constant block whose structs move a scalar
    from its registers (:mod:`..codegen.glsl_hlsl_cbuffer`, :mod:`..codegen.hlsl_glsl_block_registers`), so with
    ``push_constants_only`` only a push-constant block is checked.
    """
    for block in iter_structs(program):
        if not getattr(block, "is_cbuffer", False):
            continue
        if push_constants_only and not is_push_constant(block):
            continue
        nested = [
            member
            for member in getattr(block, "members", None) or []
            if isinstance(member, A.StructMemberNode)
            and _struct_name(member.member_type) in structs.structs
            and structs.holds_placements(
                structs.structs[_struct_name(member.member_type)].members
            )
        ]
        if not nested:
            continue
        layout = declared_buffer_layout(getattr(block, "attributes", None)) or native
        if structs.nested_placements_move(block.name, block.members, layout):
            names = ", ".join(sorted({_struct_name(m.member_type) for m in nested}))
            _refuse(
                target,
                block.name,
                f"the members of struct {names} carry @offset or @align, and {target} output declares a struct "
                "inside a constant buffer by the buffer's layout rules alone",
            )


def _struct_name(type_node):
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    if isinstance(type_node, A.NamedType) and not type_node.generic_args:
        return type_node.name
    return None


def _sized(type_node):
    """A runtime-sized array as an array of one element, which places its start like the array."""
    if isinstance(type_node, A.ArrayType) and type_node.size is None:
        return A.ArrayType(type_node.element_type, 1)
    return type_node


def _refuse(target, name, reason):
    raise MemberPlacementError(f"constant buffer '{name}': {reason}", target=target)


def _variables(program):
    yield from getattr(program, "global_variables", None) or []
    stages = getattr(program, "stages", None) or {}
    for stage in stages.values() if isinstance(stages, dict) else stages:
        yield from getattr(stage, "local_variables", None) or []


def _element_struct(structs, variable):
    """The struct a ``ConstantBuffer<T>``, an array of them, or a push-constant ``T`` holds, or ``None``."""
    var_type = getattr(variable, "var_type", None)
    element = constant_buffer_element(var_type)
    if element is None and isinstance(var_type, A.ArrayType):
        inner = var_type
        while isinstance(inner, A.ArrayType):
            inner = inner.element_type
        element = constant_buffer_element(inner)
    if element is None and is_push_constant(variable):
        element = var_type
    name = _struct_name(element) if element is not None else None
    return structs.structs.get(name) if name is not None else None


def block_array_member_offsets(struct_nodes, struct, layout, native):
    """The byte offset GLSL's ``layout(offset = N)`` states for each member of ``struct``, the ``T`` of an array of
    ``ConstantBuffer<T>`` declared with ``layout``, or ``None`` when a ``native`` block has every scalar there anyway.

    A block states the offsets of its own members only (GLSL 4.60 section 4.4.5). Raises :class:`HlslLayoutError`
    when they do not put every scalar at its declared byte: an offset that is not a multiple of the member's
    alignment, or a struct, array or matrix whose inside the two layouts place differently.
    """
    structs = _Structs.of(struct_nodes)
    declared = structs.layout_type(struct.name, struct.members, True)
    plain = structs.layout_type(struct.name, struct.members, False)
    wanted = layout_scalar_offsets(declared, layout)
    if wanted == layout_scalar_offsets(plain, native):
        return None
    placements, _size = layout_struct_placements(declared, layout, root=True)
    offsets = tuple(placement.offset for placement in placements)
    for (name, member_type), offset in zip(plain.members, offsets):
        alignment = block_alignment(member_type, native)
        if offset % alignment:
            raise HlslLayoutError(
                f"member '{name}' is at byte {offset}, which is not a multiple of its {native} alignment {alignment}"
            )
    placed = struct_type(struct.name, plain.members, offsets)
    if layout_scalar_offsets(placed, native) != wanted:
        raise HlslLayoutError(
            f"a struct, array or matrix of '{struct.name}' is laid out differently inside by the {native} rules"
        )
    return offsets


def _check_constant_buffer_arrays(structs, program, target, native):
    """Refuse an array of ``ConstantBuffer<T>`` whose ``T`` the target would lay out at other bytes than declared.

    Each element of the array is a buffer of its own, so the block :mod:`.constant_buffer_layouts` declares for one
    buffer with a declared layout cannot hold it, and HLSL and GLSL output declare the array's ``T`` once, by the
    target's own constant-buffer rules (``native``) and without member placements. The host writes each element by
    the declared ``@ buffer_layout``, or by ``native`` when there is none, with the placements of ``T`` and of the
    structs it holds. Desktop GLSL output states the offsets of the block's own members
    (:func:`block_array_member_offsets`).
    """
    for variable in _variables(program):
        if not isinstance(getattr(variable, "var_type", None), A.ArrayType):
            continue
        struct = _element_struct(structs, variable)
        if struct is None:
            continue
        declared = declared_buffer_layout(getattr(variable, "attributes", None))
        layout = declared or native
        if target in OFFSET_QUALIFIER_TARGETS:
            try:
                block_array_member_offsets(
                    structs.structs.values(), struct, layout, native
                )
            except HlslLayoutError as exc:
                raise ConstantBufferArrayLayoutError(
                    f"array of constant buffers '{variable.name}': {exc}, so the layout(offset) of GLSL's "
                    "block members cannot place it",
                    target=target,
                ) from exc
            continue
        try:
            wanted = layout_scalar_offsets(
                structs.layout_type(struct.name, struct.members, True), layout
            )
            written = layout_scalar_offsets(
                structs.layout_type(struct.name, struct.members, False), native
            )
        except HlslLayoutError as exc:
            reason = f"its elements cannot be laid out by the {layout} rules: {exc}"
        else:
            if wanted == written:
                continue
            cause = (
                f"the {declared} layout it declares"
                if declared not in (None, native)
                else f"the @offset or @align of the members of struct '{struct.name}'"
            )
            reason = (
                f"{target} output declares the struct '{struct.name}' of every element by the {native} rules "
                f"without placements, which moves members that {cause} places elsewhere"
            )
        raise ConstantBufferArrayLayoutError(
            f"array of constant buffers '{variable.name}': {reason}", target=target
        )


def _holds_placed_struct(structs, member):
    inner = _struct_name(member.member_type)
    return inner in structs.structs and structs.holds_placements(
        structs.structs[inner].members
    )


def _slang_names_registers(structs, block, layout):
    """Whether Slang output places every member of ``block`` at its declared byte.

    It writes a ``packoffset`` for each, or reads an HLSL-packed block that needs it from registers.
    """
    if layout == HLSL_CBUFFER_LAYOUT:
        return True
    if layout not in {None, STD140_LAYOUT} or any(
        isinstance(member, A.StructMemberNode) and _holds_placed_struct(structs, member)
        for member in block.members or []
    ):
        return False
    try:
        slang_placed_packoffsets(structs.layout_type(block.name, block.members, True))
    except HlslLayoutError:
        return False
    return True


def _check_blocks(structs, program, target, layouts, planned, push_constants):
    """Refuse a constant block, other than a push-constant block unless ``push_constants``, that declares no layout
    in ``planned`` and whose placements move a scalar under one of ``layouts``."""
    for block in iter_structs(program):
        if not getattr(block, "is_cbuffer", False):
            continue
        if is_push_constant(block) and not push_constants:
            continue
        layout = declared_buffer_layout(getattr(block, "attributes", None))
        if layout in planned or not structs.holds_placements(block.members):
            continue
        if target in SLANG_TARGETS and _slang_names_registers(structs, block, layout):
            continue
        if any(
            structs.placements_move(block.name, block.members, native)
            for native in layouts
        ):
            _refuse(
                target,
                block.name,
                f"its members' @offset or @align place them where {target} output does not, and the block "
                "declares no layout the generator plans",
            )


def _check_elements(structs, program, target, native, skip):
    """Refuse a ``ConstantBuffer<T>`` whose ``T`` carries placements that move a scalar under the buffer's declared
    layout, or under one of the ``native`` layouts when it declares none. A buffer with a declared layout is
    declared as a block holding one ``T`` (:mod:`.constant_buffer_layouts`), and the block planners place the members
    of a nested struct by the layout's rules alone. ``skip(variable, declared)`` exempts the buffers the generator
    places itself."""
    for variable in _variables(program):
        struct = _element_struct(structs, variable)
        if struct is None or not structs.holds_placements(struct.members):
            continue
        declared = declared_buffer_layout(getattr(variable, "attributes", None))
        if skip(variable, declared):
            continue
        layouts = (declared,) if declared is not None else native
        if any(
            structs.placements_move(struct.name, struct.members, layout)
            for layout in layouts
        ):
            _refuse(
                target,
                variable.name,
                f"the members of struct '{struct.name}' carry @offset or @align, and {target} output declares "
                f"'{struct.name}' without them",
            )


def _names(items):
    return {str(item).lower() for item in items or []}


def _storage_element(declaration):
    """``(type, is_block)`` of the value a storage declaration holds: the element of a buffer, or the struct of
    a buffer block or ``device`` reference; ``None`` for any other declaration."""
    type_node = getattr(declaration, "var_type", None) or getattr(
        declaration, "param_type", None
    )
    qualifiers = _names(getattr(declaration, "qualifiers", None))
    attributes = _names(
        getattr(attribute, "name", "")
        for attribute in getattr(declaration, "attributes", None) or []
    )
    if isinstance(type_node, A.ArrayType) and type_node.size is None:
        return (type_node.element_type, False) if "buffer" in qualifiers else None
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    if isinstance(type_node, (A.PointerType, A.ReferenceType)):
        space = str(getattr(type_node, "address_space", None) or "").lower()
        if "buffer" not in qualifiers and space != "device":
            return None
        if isinstance(type_node, A.PointerType):
            return type_node.pointee_type, False
        return type_node.referenced_type, True
    if not isinstance(type_node, A.NamedType):
        return None
    if type_node.generic_args:
        if type_node.name in _STRUCTURED_BUFFERS and len(type_node.generic_args) == 1:
            return type_node.generic_args[0], False
        return None
    if "glsl_buffer_block" in attributes or "buffer" in qualifiers:
        return type_node, True
    return None


def _storage_layout(declaration):
    """The layout a storage declaration's elements are laid out by."""
    attributes = getattr(declaration, "attributes", None) or []
    layout = declared_buffer_layout(attributes)
    for attribute in attributes:
        if layout is not None:
            break
        if str(getattr(attribute, "name", "")).lower() == "glsl_buffer_block":
            for argument in getattr(attribute, "arguments", None) or []:
                layout = str(getattr(argument, "name", argument)).strip().lower()
                break
    return layout or STD430_LAYOUT


def _storage_declarations(program):
    yield from _variables(program)
    for function in iter_functions(program):
        yield from getattr(function, "parameters", None) or []


def _check_storage_elements(structs, program, target):
    """Refuse a storage buffer or buffer block whose struct carries placements that move a scalar."""
    checked = set()
    for declaration in _storage_declarations(program):
        found = _storage_element(declaration)
        if found is None:
            continue
        element, block = found
        name = _struct_name(element)
        struct = structs.structs.get(name) if name is not None else None
        if struct is None or not structs.holds_placements(struct.members):
            continue
        layout = _storage_layout(declaration)
        if (name, layout, block) in checked:
            continue
        checked.add((name, layout, block))
        # A structured buffer places its elements like a scalar block, and a GLSL block by its own layout.
        rules = SCALAR_BLOCK_LAYOUT if layout == HLSL_STRUCTURED_LAYOUT else layout
        writes_offsets = target in SPIRV_TARGETS and layout == STD430_LAYOUT
        written = "offset" if writes_offsets else False
        if structs.storage_placements_move(name, struct.members, rules, block, written):
            dropped = "@align" if writes_offsets else "@offset or @align"
            raise MemberPlacementError(
                f"storage buffer '{getattr(declaration, 'name', '')}': the members of struct '{name}' carry "
                f"{dropped} that place them where the {layout} layout does not, and {target} output "
                f"declares '{name}' by that layout without them",
                target=target,
            )


_SLANGC_MOVES_OFFSET = "slangc moves such a [[vk::offset]] to that alignment"


def _check_slang_cbuffer(structs, block, target, name=None, moved=_SLANGC_MOVES_OFFSET):
    """slangc keeps a push-constant member's [[vk::offset(N)]] only at a multiple of its std430 alignment, and
    only where it does not overlap the member before it."""
    name = block.name if name is None else name
    for member in block.members or []:
        if not isinstance(member, A.StructMemberNode):
            continue
        if _holds_placed_struct(structs, member):
            inner = _struct_name(member.member_type)
            _refuse(
                target,
                name,
                f"member '{member.name}' holds struct '{inner}', whose @offset or @align members Slang does not "
                "place",
            )
    try:
        layout_type = structs.layout_type(block.name, block.members, True)
    except HlslLayoutError as exc:
        _refuse(target, name, str(exc))
    for (member_name, member_type), offset in zip(
        layout_type.members, layout_type.offsets or ()
    ):
        if offset is None:
            continue
        alignment = block_alignment(member_type, STD430_LAYOUT)
        if offset % alignment:
            _refuse(
                target,
                name,
                f"member '{member_name}' is at byte {offset}, which is not a multiple of its std430 alignment "
                f"{alignment}; {moved}",
            )
    try:
        # The loop above refuses a top-level offset that is not a multiple of its std430 alignment; this runs
        # the same std430 placement check DirectX runs for a push-constant block, and refuses what it cannot
        # place: overlapping offsets, and a misaligned member of a nested struct.
        block_struct_placements(layout_type, STD430_LAYOUT)
    except HlslLayoutError as exc:
        _refuse(target, name, str(exc))


def _check_slang_push_constant_struct(structs, variable, struct, target):
    """Slang output writes the ``[[vk::offset(N)]]`` of each ``@ offset(N)`` member of the struct a push-constant
    ``ConstantBuffer<T>`` holds (:mod:`..codegen.slang_push_constant_structs`), and no ``@ align(N)``.
    """
    for member in struct.members or []:
        if isinstance(member, A.StructMemberNode) and (
            member_explicit_alignment(member) is not None
        ):
            _refuse(
                target,
                variable.name,
                f"member '{member.name}' of struct '{struct.name}' carries @align, and Slang places a push-constant "
                "ConstantBuffer<T>'s members with [[vk::offset]] only",
            )
    _check_slang_cbuffer(
        structs,
        struct,
        target,
        variable.name,
        "Slang declares a push-constant ConstantBuffer<T> with std430 offsets, and "
        + _SLANGC_MOVES_OFFSET,
    )


def _check_slang(structs, program, target):
    for block in iter_structs(program):
        if getattr(block, "is_cbuffer", False) and is_push_constant(block):
            _check_slang_cbuffer(structs, block, target)
    # slangc lays a push constant out by std430, and a constant buffer by std140 for SPIR-V and by HLSL packing for
    # Direct3D.
    native = (STD140_LAYOUT, HLSL_CBUFFER_LAYOUT)
    _check_blocks(structs, program, target, native, frozenset(), False)
    for variable in _variables(program):
        if not is_push_constant(variable):
            continue
        struct = _element_struct(structs, variable)
        if struct is None or not structs.holds_placements(struct.members):
            continue
        if structs.placements_move(struct.name, struct.members, STD430_LAYOUT):
            _check_slang_push_constant_struct(structs, variable, struct, target)
    _check_elements(
        structs,
        program,
        target,
        native,
        lambda variable, _declared: is_push_constant(variable),
    )


def refuse_unplaced_storage_member_offsets(program, target) -> None:
    """Raise :class:`MemberPlacementError` for placements in a storage struct that the target would drop.

    :func:`.structured_layouts.legalize_structured_layouts` calls this before it stores buffers as words, at
    offsets its own planner computes without placements; :func:`refuse_unplaced_member_offsets` calls it for the
    buffers every generator declares.
    """
    target = str(target or "").lower()
    if target in KEEPING_TARGETS or not isinstance(program, A.ShaderNode):
        return
    _check_storage_elements(_Structs(program), program, target)


def refuse_unplaced_member_offsets(program, target) -> None:
    """Raise :class:`MemberPlacementError` for member placements the target's declarations would drop."""
    target = str(target or "").lower()
    if not isinstance(program, A.ShaderNode):
        return
    if target in KEEPING_TARGETS:
        return
    structs = _Structs(program, slang_pointers=target in SLANG_TARGETS)
    _check_storage_elements(structs, program, target)
    if target in METAL_TARGETS:
        native = (METAL_LAYOUT,)
        # Metal output plans push-constant blocks and buffers with their push-constant layout, and the structs a
        # planned block holds with their members' placements (metal_hlsl_resources).
        _check_blocks(structs, program, target, native, METAL_PLANNED_LAYOUTS, False)
        _check_elements(
            structs,
            program,
            target,
            native,
            lambda variable, declared: is_push_constant(variable)
            or declared in METAL_PLANNED_LAYOUTS,
        )
    elif target in SLANG_TARGETS:
        _check_slang(structs, program, target)
    elif target in SPIRV_TARGETS:
        # SPIR-V output places every member at its declared bytes (spirv_placed_blocks).
        return
    elif target in TARGET_LAYOUTS:
        # GLSL output places or refuses the members of a push-constant T itself (push_constant_blocks). HLSL output places them (hlsl_push_constants)
        # and reads a buffer that declares a layout from registers at the planned offsets
        # (hlsl_glsl_block_registers).
        hlsl = TARGET_LAYOUTS[target] == HLSL_CBUFFER_LAYOUT
        _check_constant_buffer_arrays(structs, program, target, TARGET_LAYOUTS[target])
        _check_nested_placements(
            structs, program, target, TARGET_LAYOUTS[target], push_constants_only=True
        )
        _check_elements(
            structs,
            program,
            target,
            (TARGET_LAYOUTS[target],),
            lambda variable, declared: is_push_constant(variable)
            or (hlsl and declared is not None)
            or (
                target in OFFSET_QUALIFIER_TARGETS
                and isinstance(variable.var_type, A.ArrayType)
            ),
        )
