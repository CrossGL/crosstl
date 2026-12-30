"""SPIR-V uniform blocks laid out at the byte offsets their source declares.

A SPIR-V ``Uniform`` block carries its layout in ``Offset``, ``ArrayStride`` and ``MatrixStride`` decorations
(SPIR-V 1.6 section 2.16.2, Vulkan 1.3 section 15.6.4), so it can hold any layout the host wrote, not only GLSL's
std140. CrossGL keeps the layout of a constant block in ``@ buffer_layout(...)`` and in the ``packoffset``,
``offset`` and ``align`` qualifiers of its members:

* an HLSL constant buffer (``hlsl_cbuffer``) packs members into 16-byte registers: ``float a[2]; float b;`` puts
  ``b`` at byte 20 and ``float c; float2 d;`` puts ``d`` at byte 4, where std140 puts them at 32 and 8 (see
  :mod:`hlsl_buffer_layout`);
* an MSL ``constant`` buffer (``metal``) uses the natural layout of its type: a ``float3`` takes 16 bytes, so
  ``float3 a; float b;`` puts ``b`` at byte 16, and a ``@ packed`` ``float3`` takes 12 bytes at 4-byte alignment
  (see :mod:`glsl_block_layout`);
* a ``packoffset(c1.y)`` or ``layout(offset = 20)`` qualifier places a member at the byte it names (see
  :mod:`buffer_member_layout`), and ``layout(align = 32)`` raises its alignment.

:func:`placed_uniform_block` computes those placements with the shared planners (:mod:`glsl_block_layout`,
:mod:`hlsl_buffer_layout`). The qualifiers of the members of a struct the block holds place them within that struct,
as they do at the root: SPIR-V decorates every struct type's members with ``Offset`` (SPIR-V 1.6 section 2.16.2), so
``struct Inner { float s; vec4 v @offset(32); }`` held by a block puts ``v`` 32 bytes after the start of the
``Inner`` value. A block whose bytes match std140 everywhere keeps the generator's std140 path;
any other block is declared through layout clones decorated with the planned offsets and strides by
:func:`decorate_placed_uniform_block`. Such offsets break the extended alignment rules Vulkan applies to uniform
buffers by default, and every one of them satisfies the scalar block layout (VK_EXT_scalar_block_layout, core in
Vulkan 1.2), so the module records the requirement as ``OpSourceExtension "GL_EXT_scalar_block_layout"``, as
glslang does for a GLSL block that needs it. A layout no planner reproduces raises
:class:`UnsupportedSPIRVFeatureError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

from ..ast import ArrayNode, ArrayType, FunctionNode, NamedType
from .array_utils import evaluate_literal_int_expression
from .buffer_member_layout import (
    member_explicit_offset,
    member_is_packed,
    member_is_row_major,
)
from .glsl_block_layout import (
    GLSL_BLOCK_LAYOUTS,
    METAL_LAYOUT,
    STD140_LAYOUT,
    block_matrix_vector_stride,
    block_struct_placements,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    layout_array_stride,
    layout_struct_placements,
    member_explicit_alignment,
)
from .hlsl_buffer_layout import (
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    HlslLayoutType,
    cbuffer_matrix_vector_stride,
    cbuffer_struct_placements,
)

__all__ = [
    "SCALAR_BLOCK_LAYOUT_SOURCE_EXTENSION",
    "PlacedUniformBlock",
    "declare_placed_struct_uniform",
    "decorate_placed_uniform_block",
    "matrix_from_column_array",
    "placed_member_type",
    "placed_struct_block",
    "placed_uniform_block",
]

SCALAR_BLOCK_LAYOUT_SOURCE_EXTENSION = "GL_EXT_scalar_block_layout"
PLACED_LAYOUTS = (HLSL_CBUFFER_LAYOUT,) + GLSL_BLOCK_LAYOUTS + (METAL_LAYOUT,)
# Layouts the std140, std430 and scalar paths of the generator never reproduce, so a block always takes placements.
ALWAYS_PLACED_LAYOUTS = (HLSL_CBUFFER_LAYOUT, METAL_LAYOUT)


@dataclass(frozen=True)
class PlacedUniformBlock:
    """The layout of a uniform block that SPIR-V must decorate member by member.

    ``layout`` names the rules nested values follow, ``layout_type`` is the block's shape with its explicit
    offsets, ``placements`` its members' offsets, and ``clone_key`` the key of the layout clones that carry the
    decorations, distinct from the clones of the std140, std430 and scalar paths.
    """

    layout: str
    layout_type: HlslLayoutType
    placements: tuple
    clone_key: str
    # Root column-major matrix members declared as arrays of their columns (see :func:`_column_array_members`).
    column_arrays: frozenset = frozenset()
    # Whether the matrices in nested structures and arrays are arrays of their columns too.
    nested_columns: bool = False


def _unsupported(feature, message, capability):
    from .SPIRV_codegen import UnsupportedSPIRVFeatureError

    return UnsupportedSPIRVFeatureError(
        feature, message, missing_capabilities=(capability,)
    )


def _block_members(node):
    return [
        member
        for member in getattr(node, "members", None) or []
        if getattr(member, "name", None) and not isinstance(member, FunctionNode)
    ]


def _member_tuple(member):
    """``(name, type, row_major, offset, alignment, packed)`` of a block or struct member."""
    if isinstance(member, ArrayNode):
        element_type = getattr(member, "element_type", getattr(member, "vtype", None))
        member_type = ArrayType(element_type, getattr(member, "size", None))
    elif getattr(member, "member_type", None) is not None:
        member_type = member.member_type
    else:
        member_type = getattr(member, "var_type", None) or getattr(member, "vtype")
    return (
        member.name,
        member_type,
        member_is_row_major(member),
        member_explicit_offset(member),
        member_explicit_alignment(member),
        member_is_packed(member),
    )


def _has_explicit_placement(members):
    return any(
        member_explicit_offset(member) is not None
        or member_explicit_alignment(member) is not None
        for member in members
    )


def _member_struct_name(member):
    """The name of the struct a member's type holds, through any array dimensions, or ``None``."""
    member_type = _member_tuple(member)[1]
    while isinstance(member_type, ArrayType):
        member_type = member_type.element_type
    if isinstance(member_type, NamedType):
        return None if member_type.generic_args else member_type.name
    if isinstance(member_type, str):
        return re.sub(r"\s*\[.*$", "", member_type).strip() or None
    return getattr(member_type, "name", None)


def _holds_explicit_placement(structs, members, stack=()):
    """Whether ``members``, or the members of a struct they hold at any depth, carry ``@offset`` or ``@align``."""
    if _has_explicit_placement(members):
        return True
    for member in members:
        name = _member_struct_name(member)
        struct = structs.get(name) if name is not None else None
        if struct is None or name in stack:
            continue
        if _holds_explicit_placement(structs, _block_members(struct), (*stack, name)):
            return True
    return False


def _block_layout_type(codegen, node, members):
    structs = getattr(codegen, "struct_declarations", None) or {}

    def struct_members(name):
        struct = structs.get(name)
        if struct is None:
            return None
        return [_member_tuple(member) for member in _block_members(struct)]

    constants = codegen.active_literal_int_constants()
    return crossgl_struct_layout_type(
        node.name,
        [_member_tuple(member) for member in members],
        struct_members,
        (node.name,),
        lambda expression: evaluate_literal_int_expression(expression, constants),
    )


def _root_placements(layout_type, layout):
    if layout == HLSL_CBUFFER_LAYOUT:
        placements, _size = cbuffer_struct_placements(layout_type)
    else:
        placements, _size = block_struct_placements(layout_type, layout, root=True)
    return tuple(placements)


def _matrix_stride(layout_type, layout):
    if layout == HLSL_CBUFFER_LAYOUT:
        return cbuffer_matrix_vector_stride(layout_type)
    return block_matrix_vector_stride(layout_type, layout)


def _value_signature(layout_type, layout):
    """The bytes a value occupies, as nested offsets and strides, under ``layout``."""
    kind = layout_type.kind
    if kind == "array":
        return (
            "array",
            layout_type.count,
            layout_array_stride(layout_type, layout),
            _value_signature(layout_type.element, layout),
        )
    if kind == "matrix":
        return (
            "matrix",
            layout_type.row_major,
            _matrix_stride(layout_type, layout),
        )
    if kind == "struct":
        placements, _size = layout_struct_placements(layout_type, layout)
        return ("struct", _placements_signature(placements, layout))
    return (kind, layout_type.scalar, layout_type.components)


def _placements_signature(placements, layout):
    return tuple(
        (
            placement.name,
            placement.offset,
            _value_signature(placement.layout_type, layout),
        )
        for placement in placements
    )


def _validator_extent(layout_type, layout, placed_size, nested_columns=False):
    """The bytes ``spirv-val`` counts for a value when it checks that members do not overlap.

    SPIR-V Tools sizes a column-major matrix as ``columns * MatrixStride``, padding included, and an array as
    ``(count - 1) * ArrayStride`` plus its element's size; other values take the bytes their layout gives them.
    With ``nested_columns`` a matrix is an array of its columns.
    """
    kind = layout_type.kind
    if kind == "matrix" and not layout_type.row_major and not nested_columns:
        return layout_type.registers * _matrix_stride(layout_type, layout)
    if kind == "array":
        element = layout_type.element
        element_size = _validator_extent(
            element, layout, _placed_value_size(element, layout), nested_columns
        )
        stride = layout_array_stride(layout_type, layout)
        return (layout_type.count - 1) * stride + element_size
    return placed_size


def _placed_value_size(layout_type, layout):
    kind = layout_type.kind
    if kind in ("scalar", "vector"):
        return layout_type.scalar_size * layout_type.components
    if kind == "matrix":
        stride = _matrix_stride(layout_type, layout)
        return stride * (layout_type.registers - 1) + (
            layout_type.scalar_size * layout_type.components
        )
    if kind == "array":
        stride = layout_array_stride(layout_type, layout)
        return stride * (layout_type.count - 1) + _placed_value_size(
            layout_type.element, layout
        )
    _placements, size = layout_struct_placements(layout_type, layout)
    return size


def _column_array_members(placements, layout):
    """Names of the root column-major matrices whose last column's padding holds the next member.

    HLSL packs ``float k`` after a ``float3x3`` into the matrix's third register, but ``spirv-val`` sizes a
    ``ColMajor`` matrix member as ``columns * MatrixStride`` and would report the two members as overlapping. The
    matrix is therefore declared as an array of its column vectors whose ``ArrayStride`` is the matrix stride: the
    same bytes, sized ``(columns - 1) * stride`` plus one column. Loads rebuild the matrix from its columns, and
    an index selects a column as it does in a matrix.
    """
    ordered = sorted(placements, key=lambda placement: placement.offset)
    names = set()
    for previous, placement in zip(ordered, ordered[1:]):
        matrix = previous.layout_type
        if matrix.kind != "matrix" or matrix.row_major:
            continue
        if placement.offset < previous.offset + _validator_extent(
            matrix, layout, previous.size
        ):
            names.add(previous.name)
    return frozenset(names)


def _check_validator_extents(
    struct_name, placements, layout, column_arrays=frozenset(), nested_columns=False
):
    """Refuse members that start inside the padding ``spirv-val`` counts as part of the member before them.

    A column-major matrix whose last column leaves room for the next member is declared as an array of its
    columns: a root member of the block through ``column_arrays`` (see :func:`_column_array_members`), one in a
    nested struct or an array through ``nested_columns``.
    """
    ordered = sorted(placements, key=lambda placement: placement.offset)
    for previous, placement in zip(ordered, ordered[1:]):
        if previous.name in column_arrays:
            end = previous.offset + previous.size
        else:
            end = previous.offset + _validator_extent(
                previous.layout_type, layout, previous.size, nested_columns
            )
        if placement.offset < end:
            raise HlslLayoutError(
                f"member '{placement.name}' of '{struct_name}' at byte {placement.offset} lies in the padding "
                f"SPIR-V counts as part of '{previous.name}' (bytes {previous.offset} to {end}): a column-major "
                "matrix member takes its whole last column stride"
            )
    for placement in placements:
        nested = placement.layout_type
        while nested.kind == "array":
            nested = nested.element
        if nested.kind == "struct":
            nested_placements, _size = layout_struct_placements(nested, layout)
            _check_validator_extents(
                nested.struct_name,
                nested_placements,
                layout,
                nested_columns=nested_columns,
            )


def _without_placements(layout_type):
    """``layout_type`` with the explicit offsets and alignments of every struct in it removed."""
    if layout_type.kind == "array":
        return replace(layout_type, element=_without_placements(layout_type.element))
    if layout_type.kind != "struct":
        return layout_type
    return replace(
        layout_type,
        members=tuple(
            (name, _without_placements(member_type))
            for name, member_type in layout_type.members
        ),
        offsets=(),
        alignments=(),
    )


def _plain_signature(layout_type, layout):
    """The placements of a block's members under ``layout`` without explicit offsets or alignments, its own or
    those of the structs it holds, or ``None`` when ``layout`` has no layout for one (a packed vector).
    """
    plain_type = _without_placements(layout_type)
    try:
        plain = _root_placements(plain_type, layout)
        return _placements_signature(plain, layout)
    except HlslLayoutError:
        return None


def placed_uniform_block(
    codegen, node, plain_layout=STD140_LAYOUT
) -> PlacedUniformBlock | None:
    """The placements of a ``cbuffer`` whose bytes differ from ``plain_layout``, or ``None`` for that path.

    ``plain_layout`` is the layout the generator's own path gives the block: std140 for a uniform block, and the
    declared layout or std430 for a push-constant block, which is also the rule set its members follow. Blocks
    without explicit placements that declare std430 or scalar keep their own path, and so does a block the
    planners place exactly as ``plain_layout`` does.
    """
    layout = declared_buffer_layout(getattr(node, "attributes", None)) or plain_layout
    members = _block_members(node)
    explicit = _holds_explicit_placement(
        getattr(codegen, "struct_declarations", None) or {}, members
    )
    if layout not in ALWAYS_PLACED_LAYOUTS and not explicit:
        return None
    if layout not in PLACED_LAYOUTS:
        raise _unsupported(
            "uniform block layout",
            f"SPIR-V uniform block '{node.name}' declares the {layout} layout, which the SPIR-V emitter does not "
            "place yet",
            f"spirv.uniform_block.{layout}_layout",
        )
    try:
        layout_type = _block_layout_type(codegen, node, members)
        placements = _root_placements(layout_type, layout)
        if _placements_signature(placements, layout) == _plain_signature(
            layout_type, plain_layout
        ):
            return None
        column_arrays = _column_array_members(placements, layout)
        nested_columns = False
        try:
            _check_validator_extents(node.name, placements, layout, column_arrays)
        except HlslLayoutError:
            nested_columns = True
            _check_validator_extents(
                node.name, placements, layout, column_arrays, nested_columns
            )
    except HlslLayoutError as exc:
        raise _unsupported(
            "uniform block layout",
            f"Cannot reproduce the {layout} layout of uniform block '{node.name}' in SPIR-V: {exc}",
            f"spirv.uniform_block.{layout}_layout",
        ) from exc
    clone_key = f"placed_{layout}_by_column" if nested_columns else f"placed_{layout}"
    return PlacedUniformBlock(
        layout, layout_type, placements, clone_key, column_arrays, nested_columns
    )


def placed_member_type(codegen, member_type, member_name, plan: PlacedUniformBlock):
    """The SPIR-V type of a member of a placed block: its layout clone, or an array of a matrix's columns."""
    if member_name in plan.column_arrays:
        return _column_array_type(codegen, member_type, member_name, plan)
    if plan.nested_columns:
        for placement in plan.placements:
            if placement.name == member_name:
                return _type_by_column(
                    codegen, member_type, member_name, placement.layout_type, plan
                )
    return codegen.storage_layout_type(member_type, plan.clone_key)


def _column_array_type(codegen, member_type, member_name, plan):
    """An array of the columns of the matrix ``member_type``."""
    matrix_info = codegen.matrix_type_info_from_type(member_type)
    if matrix_info is None:
        raise _unsupported(
            "uniform block layout",
            f"SPIR-V uniform block member '{member_name}' is not a matrix type",
            f"spirv.uniform_block.{plan.layout}_layout",
        )
    column_type, columns = matrix_info
    array_type = codegen.register_layout_array_type(
        column_type, columns, f"{plan.clone_key}_columns"
    )
    codegen.matrix_column_arrays[array_type.id] = member_type
    return array_type


def _type_by_column(codegen, member_type, name, layout_type, plan):
    """The layout clone of ``member_type`` whose column-major matrices are arrays of their columns."""
    if layout_type.kind == "matrix" and not layout_type.row_major:
        return _column_array_type(codegen, member_type, name, plan)
    if layout_type.kind == "array":
        element_type, size = codegen.array_type_info_from_type(member_type)
        element = _type_by_column(
            codegen, element_type, name, layout_type.element, plan
        )
        return codegen.register_layout_array_type(element, size, plan.clone_key)
    if layout_type.kind == "struct":
        members = codegen.current_struct_members[member_type.type.base_type]
        held = [
            (_type_by_column(codegen, held_type, held_name, layout, plan), held_name)
            for (held_type, held_name), (_, layout) in zip(members, layout_type.members)
        ]
        return codegen.register_layout_struct_type(member_type, plan.clone_key, held)
    return codegen.storage_layout_type(member_type, plan.clone_key)


def matrix_from_column_array(codegen, value, array_type):
    """Rebuild a matrix value from a loaded array of its columns."""
    column_type, columns = codegen.array_type_info_from_type(array_type)
    return codegen.composite_construct(
        codegen.matrix_column_arrays[array_type.id],
        [
            codegen.composite_extract(value, column_type, index)
            for index in range(int(columns))
        ],
    )


def _decorate_once(codegen, type_id, decoration, value, decorated):
    """Record ``decoration value`` on a shared clone type, refusing a clone two layouts would decorate apart."""
    key = (type_id.id, decoration)
    previous = decorated.get(key)
    if previous is not None:
        if previous != value:
            raise _unsupported(
                "uniform block layout",
                f"the SPIR-V type {type_id.type.base_type} would need {decoration} {previous} and {value} in "
                "one module",
                "spirv.uniform_block.shared_layout_type",
            )
        return False
    decorated[key] = value
    codegen.decorations.append(f"OpDecorate %{type_id.id} {decoration} {value}")
    return True


def _decorate_value(codegen, type_id, layout_type, layout, decorated):
    """Decorate the array strides and nested struct offsets of a value of ``layout_type``."""
    kind = layout_type.kind
    if type_id.id in codegen.matrix_column_arrays:
        stride = _matrix_stride(layout_type, layout)
        _decorate_once(codegen, type_id, "ArrayStride", stride, decorated)
        return
    if kind == "array":
        array_info = codegen.array_type_info_from_type(type_id)
        if array_info is None:
            raise HlslLayoutError(f"{type_id.type.base_type} is not an array type")
        _decorate_once(
            codegen,
            type_id,
            "ArrayStride",
            layout_array_stride(layout_type, layout),
            decorated,
        )
        _decorate_value(codegen, array_info[0], layout_type.element, layout, decorated)
        return
    if kind != "struct" or type_id.id in codegen.placed_uniform_structs:
        return
    codegen.placed_uniform_structs.add(type_id.id)
    placements, _size = layout_struct_placements(layout_type, layout)
    _decorate_members(codegen, type_id, placements, layout, decorated)


def _innermost_matrix(codegen, type_id, layout_type):
    """The layout of the SPIR-V matrix in ``type_id``, or in the array it is, if there is one."""
    while layout_type.kind == "array":
        type_id = codegen.array_type_info_from_type(type_id)[0]
        layout_type = layout_type.element
    is_matrix = (
        layout_type.kind == "matrix" and type_id.id not in codegen.matrix_column_arrays
    )
    return layout_type if is_matrix else None


def _decorate_members(codegen, struct_type, placements, layout, decorated):
    members = codegen.current_struct_members.get(struct_type.type.base_type) or []
    if len(members) != len(placements):
        raise HlslLayoutError(
            f"{struct_type.type.base_type} has {len(members)} SPIR-V members but {len(placements)} placements"
        )
    for index, ((member_type, _name), placement) in enumerate(zip(members, placements)):
        codegen.decorations.append(
            f"OpMemberDecorate %{struct_type.id} {index} Offset {placement.offset}"
        )
        matrix = _innermost_matrix(codegen, member_type, placement.layout_type)
        if matrix is not None:
            orientation = "RowMajor" if matrix.row_major else "ColMajor"
            codegen.decorations.append(
                f"OpMemberDecorate %{struct_type.id} {index} {orientation}"
            )
            codegen.decorations.append(
                f"OpMemberDecorate %{struct_type.id} {index} MatrixStride "
                f"{_matrix_stride(matrix, layout)}"
            )
        _decorate_value(codegen, member_type, placement.layout_type, layout, decorated)


def decorate_placed_uniform_block(codegen, block_type, plan: PlacedUniformBlock):
    """Decorate ``block_type`` (built from ``plan.clone_key`` clones) with the offsets and strides of ``plan``."""
    if codegen.type_contains_bfloat16(block_type):
        codegen.require_bfloat16_storage(uniform=True)
    decorated = codegen.placed_uniform_decorations
    codegen.decorations.append(f"OpDecorate %{block_type.id} Block")
    try:
        _decorate_members(
            codegen,
            block_type,
            plan.placements,
            plan.layout,
            decorated,
        )
    except HlslLayoutError as exc:
        raise _unsupported(
            "uniform block layout",
            f"Cannot decorate the {plan.layout} layout of uniform block {block_type.type.base_type} in SPIR-V: "
            f"{exc}",
            f"spirv.uniform_block.{plan.layout}_layout",
        ) from exc
    codegen.require_source_extension(SCALAR_BLOCK_LAYOUT_SOURCE_EXTENSION)


def placed_struct_block(
    codegen, node, logical_type, plain_layout=STD140_LAYOUT
) -> PlacedUniformBlock | None:
    """The placements of a ``ConstantBuffer<T> name`` block whose bytes differ from ``plain_layout``, or ``None``.

    The members come from the declaration of ``T`` and the rule set from the variable ``node``, so a member
    ``float a @offset(16);`` of ``T`` lands at byte 16 as it does in a ``cbuffer`` block, and a placement the
    rule set refuses (misaligned or overlapping) raises :class:`UnsupportedSPIRVFeatureError`.
    """
    structs = getattr(codegen, "struct_declarations", None) or {}
    struct = structs.get(logical_type.type.base_type)
    if struct is None:
        return None
    view = SimpleNamespace(
        name=struct.name,
        members=getattr(struct, "members", None) or [],
        attributes=getattr(node, "attributes", None),
    )
    return placed_uniform_block(codegen, view, plain_layout=plain_layout)


def declare_placed_struct_uniform(codegen, node, logical_type):
    """Declare ``ConstantBuffer<T> name`` as a ``Uniform`` block at the placements of :func:`placed_struct_block`.

    Returns the variable, or ``None`` when ``T`` is not a struct or the block keeps the std140 path. The block
    type is a layout clone of ``T`` of its own, so neither ``Block`` nor the planned offsets reach a ``T`` that
    another block holds as a member.
    """
    members = codegen.current_struct_members.get(logical_type.type.base_type)
    if members is None:
        return None
    plan = placed_struct_block(codegen, node, logical_type)
    if plan is None:
        return None
    laid_out = [
        (placed_member_type(codegen, member_type, member_name, plan), member_name)
        for member_type, member_name in members
    ]
    block_type = codegen.register_layout_struct_type(
        logical_type, f"{plan.clone_key}_block", laid_out
    )
    decorate_placed_uniform_block(codegen, block_type, plan)
    variable = codegen.create_variable(block_type, "Uniform", node.name)
    descriptor_set, binding = codegen.resource_descriptor_slot(node)
    codegen.decorations.append(
        f"OpDecorate %{variable.id} DescriptorSet {descriptor_set}"
    )
    codegen.decorations.append(f"OpDecorate %{variable.id} Binding {binding}")
    codegen.uniform_buffers.append(variable)
    codegen.register_global_variable_name(node.name, variable, "Uniform")
    return variable
