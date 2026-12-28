"""CrossGL constant blocks (``cbuffer``) as rust-gpu uniform and push-constant structs.

A CrossGL ``cbuffer Params @binding(3) { float scale; vec3 tint; };`` is one block whose members a shader reads by
their bare names. Its bytes follow the rules the block declares: std140 when it names none, std430 for a
``@push_constant`` block, or the ``@buffer_layout(...)`` it names, with the ``@offset`` and ``@align`` of its members
(:mod:`.glsl_block_layout`, :mod:`.hlsl_buffer_layout`). rust-gpu binds such a block as an entry-point parameter
``#[spirv(uniform, descriptor_set = S, binding = B)] params: &Params`` (or ``#[spirv(push_constant)]``) whose type is
a ``#[repr(C)]`` struct, and rustc_codegen_spirv decorates each member with the offset of its Rust layout.

:func:`lower_rust_gpu_constant_blocks` declares that struct and a ``uniform Params params`` variable with the block's
binding attributes, which the generator binds like any other uniform value, and rewrites every read of a member into
a read through ``params``. The struct places each member at the byte the block's layout gives it:

* a member whose Rust type lays out every scalar where the block does (``float``, ``vec3``, ``vec4[2]``, ``mat4``,
  a struct whose ``#[repr(C)]`` layout is the block's) keeps its type; ``u32`` fields fill any gap before it, as
  std140 leaves after ``vec3 a; vec4 b;`` and HLSL packing does not;
* a ``bool`` or ``bvecN`` member is held as ``u32`` or ``UVecN``, which a buffer can hold, and read as
  ``x != 0u`` or ``notEqual(x, uvecN(0u))``;
* an array of scalars or vectors whose elements sit 16 bytes apart (std140 and HLSL packing) is held as an array
  of 16-byte vectors and an element read takes the components it needs (``w[i]`` reads ``params.w[i].x``, and a
  ``bool`` array's ``flags[i]`` reads ``params.flags[i].x != 0u``); a matrix
  whose columns, or rows for ``@row_major``, sit 16 bytes apart is held as one 16-byte vector per column (row), and
  a read builds the matrix again (``mat2(m[0].xy, m[1].xy)``, transposed for rows), an array of such matrices
  indexing ``i * R + r``;
* a struct whose own layout has padding ``#[repr(C)]`` does not leave, or that holds ``bool`` values or such arrays
  and matrices, and an array of one, is held as a second struct ``<Name>_<layout>`` whose fields follow these rules. A
  read of a member goes through the held field, and a read of the whole value builds the program's struct again;
* an array of arrays is held as an array of what holds one of its rows.

glam's ``Vec4``, ``Mat2`` and ``Mat4`` are 16-byte aligned and its other vector and matrix types are aligned to their
component (:mod:`.rust_gpu_layouts`). A member none of these forms places at its
offset, a ``bool`` array whose elements are not 16 bytes apart and a whole read of an array of more than
``_WHOLE_READ`` elements that needs converting are refused with the member named.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    ArrayNode,
    ArrayType,
    AttributeNode,
    BinaryOpNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    NamedType,
    PrimitiveType,
    StructMemberNode,
    StructNode,
    TypeNode,
    VariableNode,
    VectorType,
)
from ..semantics.rewrite import child_slots, clone, get_child, is_pure, set_child
from ..semantics.scoped_walk import ScopedWalker, program_stages
from .buffer_member_layout import (
    member_explicit_offset,
    member_is_packed,
    member_is_row_major,
)
from .glsl_block_layout import (
    STD140_LAYOUT,
    STD430_LAYOUT,
    block_struct_placements,
    crossgl_struct_layout_type,
    declared_buffer_layout,
    layout_struct_placements,
    member_explicit_alignment,
)
from .glsl_hlsl_cbuffer import (
    layout_array_stride,
    layout_matrix_vector_stride,
    layout_scalar_offsets,
)
from .hlsl_buffer_layout import (
    BUFFER_LAYOUT_ATTRIBUTE,
    HLSL_CBUFFER_LAYOUT,
    HlslLayoutError,
    align_to,
    cbuffer_struct_placements,
)
from .push_constant_blocks import is_push_constant
from .rust_gpu_constants import rust_integer_constants

__all__ = ["CONSTANT_BLOCK_FLAG", "lower_rust_gpu_constant_blocks"]

# Python attribute of the ``uniform`` variable a block became: its struct is laid out here, not by std140.
CONSTANT_BLOCK_FLAG = "rust_gpu_constant_block"

_RUST_SCALARS = frozenset({"float", "int", "uint", "double", "long", "ulong"})
_REGISTER_VECTORS = {"float": "vec4", "int": "ivec4", "uint": "uvec4", "bool": "uvec4"}
_REGISTER = 16
_WORD = 4
_COMPONENTS = "xyzw"
# Elements a whole-array read may convert one by one.
_WHOLE_READ = 64


class _Unplaced(Exception):
    """A member the struct cannot hold at its offset; the message is the refusal reason."""


@dataclass
class _Member:
    """One member of a block: its offset and the form the struct holds it in."""

    name: str
    offset: int
    storage: TypeNode
    form: str  # "direct", "bool", "registers", "struct" or "rows"
    size: int = 0
    align: int = _WORD
    components: int = 0
    registers: int = 1
    count: int | None = None
    matrix: tuple | None = (
        None  # (vector count, row_major) of a matrix read from its registers
    )
    boolean: bool = False  # registers that hold bool values as u32 words
    struct: str = ""  # the program's struct a held struct stands for
    fields: (
        tuple
    ) = ()  # the members of a held struct, in the order the program's struct declares them
    row: _Member | None = None  # one element of an array of arrays ("rows")


def _members(node):
    return [
        member
        for member in getattr(node, "members", None) or []
        if getattr(member, "name", None) and not isinstance(member, FunctionNode)
    ]


def _member_type(member):
    if isinstance(member, ArrayNode):
        element = getattr(member, "element_type", getattr(member, "vtype", None))
        return ArrayType(element, getattr(member, "size", None))
    return (
        getattr(member, "member_type", None)
        or getattr(member, "var_type", None)
        or getattr(member, "vtype", None)
    )


def _member_tuple(member):
    """``(name, type, row_major, offset, alignment, packed)``, as :func:`.crossgl_struct_layout_type` reads them."""
    return (
        member.name,
        _member_type(member),
        member_is_row_major(member),
        member_explicit_offset(member),
        member_explicit_alignment(member),
        member_is_packed(member),
    )


def _block_layout(cbuffer):
    declared = declared_buffer_layout(getattr(cbuffer, "attributes", None))
    if declared is not None:
        return declared
    return STD430_LAYOUT if is_push_constant(cbuffer) else STD140_LAYOUT


def _structs(ast):
    structs = {}
    for struct in getattr(ast, "structs", None) or []:
        if isinstance(struct, StructNode):
            structs[struct.name] = struct
    for stage in program_stages(ast):
        for struct in getattr(stage, "local_structs", None) or []:
            if isinstance(struct, StructNode):
                structs[struct.name] = struct
    return structs


# Layouts ----------------------------------------------------------------------------------------------------------
def _holds_bool(layout_type):
    if layout_type.kind in ("scalar", "vector", "matrix"):
        return layout_type.scalar == "bool"
    if layout_type.kind == "array":
        return _holds_bool(layout_type.element)
    return any(_holds_bool(member) for _name, member in layout_type.members)


def _rust_shape(layout_type, path):
    """``(size, alignment, scalar offsets)`` of the ``#[repr(C)]`` Rust value the generator writes for a type."""
    kind = layout_type.kind
    if kind in ("scalar", "vector", "matrix"):
        if layout_type.scalar not in _RUST_SCALARS:
            raise _Unplaced(
                f"'{path}' holds {layout_type.scalar} values, which a rust-gpu buffer struct does not hold"
            )
        width = layout_type.scalar_size
    if kind == "scalar":
        return width, width, [0]
    if kind == "vector":
        count = layout_type.components
        align = 16 if (layout_type.scalar, count) == ("float", 4) else width
        return width * count, align, [k * width for k in range(count)]
    if kind == "matrix":
        columns, rows = layout_type.registers, layout_type.components
        if layout_type.row_major:
            raise _Unplaced(f"'{path}' is a row-major matrix")
        # glam's Mat2 and every matrix of Vec4 columns start on a 16-byte boundary.
        aligned = rows == 4 or (columns, rows) == (2, 2)
        align = 16 if layout_type.scalar == "float" and aligned else width
        count = columns * rows
        return count * width, align, [k * width for k in range(count)]
    if kind == "array":
        size, align, offsets = _rust_shape(layout_type.element, f"{path}[]")
        return (
            size * layout_type.count,
            align,
            [i * size + o for i in range(layout_type.count) for o in offsets],
        )
    cursor = 0
    align = 1
    offsets = []
    for name, member in layout_type.members:
        size, member_align, member_offsets = _rust_shape(member, f"{path}.{name}")
        cursor = align_to(cursor, member_align)
        offsets += [cursor + o for o in member_offsets]
        cursor += size
        align = max(align, member_align)
    return align_to(cursor, align), align, offsets


def _primitive(name):
    return PrimitiveType(name)


def _storage_scalar(layout_type):
    """The CrossGL type of a ``bool`` or ``bvecN`` member's ``uint`` storage."""
    if layout_type.kind == "scalar":
        return _primitive("uint")
    return VectorType(_primitive("uint"), layout_type.components)


def _uint_layout(layout_type):
    return replace(layout_type, scalar="uint")


def _direct(name, layout_type, offset, layout, member_type):
    """The member at ``offset`` with its own (or, for a ``bool``, its ``uint``) type, else ``_Unplaced``."""
    form = "direct"
    storage = member_type
    if _holds_bool(layout_type):
        if layout_type.kind not in ("scalar", "vector"):
            raise _Unplaced(
                f"'{name}' holds bool values inside an array or struct; the rust-gpu output holds a "
                "constant block's bool and bvec members only as u32 words"
            )
        layout_type = _uint_layout(layout_type)
        form = "bool"
        storage = _storage_scalar(layout_type)
    size, align, offsets = _rust_shape(layout_type, name)
    expected = layout_scalar_offsets(layout_type, layout, 0)
    if offset % align:
        raise _Unplaced(
            f"'{name}' is at {layout} offset {offset}, which its rust-gpu type, aligned to {align} bytes, "
            "cannot start at"
        )
    if offsets != expected:
        raise _Unplaced(
            f"'{name}' lays out its values at {layout} offsets {expected[:6]}, rust-gpu at {offsets[:6]}"
        )
    return _Member(name, offset, storage, form, size=size, align=align)


def _registers(name, layout_type, offset, layout):
    """The member as an array of 16-byte vectors, for std140 and HLSL arrays and matrices, else ``None``."""
    count = None
    element = layout_type
    if layout_type.kind == "array":
        count = layout_type.count
        element = layout_type.element
    if (
        element.kind not in ("scalar", "vector", "matrix")
        or element.scalar not in _REGISTER_VECTORS
    ):
        return None
    matrix = None
    registers = 1
    components = element.components
    if element.kind == "matrix":
        if element.scalar != "float":
            return None
        if layout_matrix_vector_stride(element, layout) != _REGISTER:
            return None
        registers = element.registers
        matrix = (element.registers, element.row_major)
    elif count is None:
        return None
    if (
        count is not None
        and layout_array_stride(layout_type, layout) != _REGISTER * registers
    ):
        return None
    if offset % _REGISTER:
        return None
    width = element.scalar_size
    held = [
        offset + (i * registers + r) * _REGISTER + k * width
        for i in range(count or 1)
        for r in range(registers)
        for k in range(components)
    ]
    if held != layout_scalar_offsets(layout_type, layout, offset):
        return None
    total = (count or 1) * registers
    storage = ArrayType(
        NamedType(_REGISTER_VECTORS[element.scalar]),
        LiteralNode(total, _primitive("int")),
    )
    return _Member(
        name,
        offset,
        storage,
        "registers",
        size=_REGISTER * total,
        align=_REGISTER,
        components=components,
        registers=registers,
        count=count,
        matrix=matrix,
        boolean=element.scalar == "bool",
    )


def _check_uniform(placement, layout, name):
    """Refuse an array or structure that Vulkan puts in no uniform block.

    Without the ``uniformBufferStandardLayout`` feature their alignment and an array's stride are multiples of 16
    bytes there (Vulkan specification, Offset and Stride Assignment). MSL and std430 pack them closer.
    """
    layout_type, offset = placement.layout_type, placement.offset
    if layout_type.kind not in ("array", "struct"):
        return
    stride = (
        layout_array_stride(layout_type, layout) if layout_type.kind == "array" else 0
    )
    if offset % _REGISTER or stride % _REGISTER:
        what = f"has the array stride {stride}" if stride % _REGISTER else "starts there"  # fmt: skip
        raise _Unplaced(
            f"'{name}' is at {layout} offset {offset} and {what}, and a Vulkan uniform block holds arrays and "
            "structures at multiples of 16 bytes"
        )
    element = layout_type.element if layout_type.kind == "array" else layout_type
    if element.kind == "struct":
        for member in layout_struct_placements(element, layout)[0]:
            _check_uniform(member, layout, f"{name}.{member.name}")


class _Planner:
    """Plans the members of the structs that hold the constant blocks of one program."""

    def __init__(self, ast, constants, taken):
        self.structs = _structs(ast)
        self.constants = constants
        self.taken = taken
        self.held = {}

    def struct_members(self, name):
        struct = self.structs.get(name)
        if struct is None:
            return None
        return [_member_tuple(member) for member in _members(struct)]

    def constant_value(self, expression):
        if isinstance(expression, IdentifierNode) and expression.name in self.constants:
            return self.constants[expression.name].value
        return None

    def block(self, cbuffer):
        """The members of the struct a block becomes, in declaration order."""
        layout = _block_layout(cbuffer)
        members = _members(cbuffer)
        try:
            layout_type = crossgl_struct_layout_type(
                cbuffer.name,
                [_member_tuple(member) for member in members],
                self.struct_members,
                (cbuffer.name,),
                self.constant_value,
            )
            if layout == HLSL_CBUFFER_LAYOUT:
                placements, _size = cbuffer_struct_placements(layout_type)
            else:
                placements, _size = block_struct_placements(
                    layout_type, layout, root=True
                )
            if not is_push_constant(cbuffer):
                for placement in placements:
                    _check_uniform(placement, layout, placement.name)
            return self.members(placements, members, layout)
        except HlslLayoutError as error:
            raise _Unplaced(str(error)) from None

    def members(self, placements, members, layout):
        return [
            self.place(
                placement.name,
                placement.layout_type,
                placement.offset,
                layout,
                _member_type(member),
            )
            for placement, member in zip(placements, members)
        ]

    def place(self, name, layout_type, offset, layout, member_type):
        try:
            return _direct(name, layout_type, offset, layout, member_type)
        except _Unplaced as reason:
            held = _registers(name, layout_type, offset, layout)
            if held is None:
                held = self.held_struct(name, layout_type, offset, layout)
            if held is None:
                held = self.held_rows(name, layout_type, offset, layout, member_type)
            if held is None:
                raise reason
            return held

    def held_rows(self, name, layout_type, offset, layout, member_type):
        """The member, an array of arrays, held as an array of what holds one of its rows, else ``None``."""
        if layout_type.kind != "array" or layout_type.element.kind != "array":
            return None
        row = self.place(
            f"{name}[]",
            layout_type.element,
            offset,
            layout,
            getattr(member_type, "element_type", None),
        )
        count = layout_type.count
        if row.form == "direct" or row.size != layout_array_stride(layout_type, layout):
            return None
        return _Member(
            name,
            offset,
            ArrayType(row.storage, LiteralNode(count, _primitive("int"))),
            "rows",
            size=row.size * count,
            align=row.align,
            count=count,
            row=row,
        )

    def held_struct(self, name, layout_type, offset, layout):
        """The member, a struct or an array of structs, held as a struct with padding fields, else ``None``."""
        count = layout_type.count if layout_type.kind == "array" else None
        element = layout_type if count is None else layout_type.element
        struct = self.structs.get(element.struct_name)
        if element.kind != "struct" or struct is None:
            return None
        placements, size = layout_struct_placements(element, layout)
        fields = self.members(placements, _members(struct), layout)
        align = max((field.align for field in fields), default=_WORD)
        size = align_to(size, align)
        if count is not None:
            size = layout_array_stride(layout_type, layout)
        if offset % align or size % align:
            raise _Unplaced(
                f"'{name}' is at {layout} offset {offset} with {size}-byte elements, which its rust-gpu struct, "
                f"aligned to {align} bytes, cannot be"
            )
        storage = NamedType(self.declare(struct.name, layout, fields, size))
        if count is not None:
            storage = ArrayType(storage, LiteralNode(count, _primitive("int")))
        return _Member(
            name,
            offset,
            storage,
            "struct",
            size=size * (count or 1),
            align=align,
            count=count,
            struct=struct.name,
            fields=tuple(fields),
        )

    def declare(self, name, layout, fields, size):
        """The name of the struct that holds ``name`` in ``size`` bytes under ``layout``."""
        key = (name, layout, size)
        if key not in self.held:
            held = _fresh(f"{name}_{layout}", self.taken)
            members = [
                StructMemberNode(field, field_type)
                for field, field_type in _fields(fields, size)
            ]
            self.held[key] = StructNode(held, members)
        return self.held[key].name


def _fields(planned, size=0):
    """``(name, CrossGL type)`` of each struct field: the members, after ``u32`` fields that fill each gap, and the
    ``u32`` fields that fill the struct up to ``size`` bytes."""
    taken = {member.name for member in planned}
    fields = []
    cursor = 0
    pad = 0

    def fill(gap, what):
        nonlocal pad
        if gap % _WORD:
            raise _Unplaced(f"{what} {gap} bytes after the member before it")
        for _word in range(gap // _WORD):
            while f"_pad{pad}" in taken:
                pad += 1
            fields.append((f"_pad{pad}", _primitive("uint")))
            pad += 1

    for member in sorted(planned, key=lambda m: m.offset):
        if member.offset < cursor:
            raise _Unplaced(f"'{member.name}' overlaps the member before it")
        fill(member.offset - cursor, f"'{member.name}' starts")
        fields.append((member.name, member.storage))
        cursor = member.offset + member.size
    fill(max(size - cursor, 0), "the struct ends")
    return fields


# Reads ------------------------------------------------------------------------------------------------------------
class _Sentinel(TypeNode):
    """Declares a block member in the walker's scope, so a read of it can be told from a shadowing local."""

    def __init__(self, block, member):
        super().__init__()
        self.block = block
        self.member = member


class _MemberReads(ScopedWalker):
    """Finds every identifier that reads a member of one of the lowered blocks."""

    def __init__(self, program, sentinels):
        self.sentinels = sentinels
        self.found = {}
        super().__init__(program)
        scope = self.scope
        scope.declare_cbuffer = self._declare_block
        for cbuffer in getattr(program, "cbuffers", None) or []:
            self._declare_block(cbuffer)

    def _declare_block(self, cbuffer):
        for member in _members(cbuffer):
            sentinel = self.sentinels.get((id(cbuffer), member.name))
            if sentinel is None:
                self.scope.declare(member.name, _member_type(member))
            else:
                self.scope.declare(member.name, sentinel)

    def visit(self, node):
        if isinstance(node, IdentifierNode):
            declared = self.scope.lookup(node.name)
            if isinstance(declared, _Sentinel):
                self.found[id(node)] = declared


def _literal(value, type_name="int"):
    return LiteralNode(value, _primitive(type_name))


def _components(expr, count):
    if count == 4:
        return expr
    return MemberAccessNode(expr, _COMPONENTS[:count])


def _offset_index(index, scale, offset):
    if isinstance(index, LiteralNode) and isinstance(index.value, int):
        return _literal(index.value * scale + offset)
    index = clone(index)
    scaled = index if scale == 1 else BinaryOpNode(index, "*", _literal(scale))
    return scaled if offset == 0 else BinaryOpNode(scaled, "+", _literal(offset))


def _bool_value(words, components):
    """The bool (``components`` 1) or bvec value of ``u32`` words: ``x != 0u`` or ``notEqual(x, uvecN(0u))``."""
    if components > 1:
        zero = FunctionCallNode(
            IdentifierNode(f"uvec{components}"), [_literal(0, "uint")]
        )
        return FunctionCallNode(IdentifierNode("notEqual"), [words, zero])
    return BinaryOpNode(words, "!=", _literal(0, "uint"))


@dataclass
class _Held:
    """A place in a block's struct: the expression that names it and the form it has there."""

    place: object
    member: _Member

    def register(self, index):
        return ArrayAccessNode(clone(self.place), index)

    def field(self, member):
        return _Held(MemberAccessNode(clone(self.place), member.name), member)

    def element(self, index):
        """The value of element ``index`` of an array, or of a column of a column-major matrix."""
        member = self.member
        if member.form == "struct":
            return _Held(self.register(index), replace(member, count=None)).value()
        if member.form == "rows":
            return _Held(self.register(index), member.row).value()
        if member.count is not None and member.matrix is not None:
            return self.matrix(index)
        element = _components(self.register(index), member.components)
        return _bool_value(element, member.components) if member.boolean else element

    def matrix(self, index):
        member = self.member
        count, row_major = member.matrix
        shape = count if count == member.components else f"{count}x{member.components}"
        vectors = [
            _components(
                self.register(_offset_index(index, member.registers, r)),
                member.components,
            )
            for r in range(member.registers)
        ]
        matrix = FunctionCallNode(IdentifierNode(f"mat{shape}"), vectors)
        if row_major:
            return FunctionCallNode(IdentifierNode("transpose"), [matrix])
        return matrix

    def value(self):
        """The CrossGL value the place holds."""
        member = self.member
        if member.form == "direct":
            return self.place
        if member.form == "bool":
            storage = member.storage
            components = storage.size if isinstance(storage, VectorType) else 1
            return _bool_value(self.place, components)
        if member.count is not None:
            elements = [self.element(_literal(i)) for i in range(member.count)]
            return ArrayLiteralNode(elements)
        if member.form == "registers":
            return self.matrix(_literal(0))
        values = [self.field(field).value() for field in member.fields]
        return FunctionCallNode(IdentifierNode(member.struct), values)

    def converted_elements(self):
        """The array elements :meth:`value` converts one by one."""
        member = self.member
        if member.form == "rows":
            return member.count * _Held(self.place, member.row).converted_elements()
        own = member.count or 1 if member.form in ("registers", "struct") else 1
        return own * max(
            (self.field(field).converted_elements() for field in member.fields),
            default=1,
        )


class _Rewriter:
    def __init__(self, found, refuse):
        self.found = found
        self.refuse = refuse

    def held(self, node):
        """The place of a block's struct that ``node`` names, or ``None``."""
        if isinstance(node, IdentifierNode) and id(node) in self.found:
            sentinel = self.found[id(node)]
            block = IdentifierNode(sentinel.block)
            place = MemberAccessNode(block, sentinel.member.name)
            return _Held(place, sentinel.member)
        if isinstance(node, MemberAccessNode):
            held = self.held(node.object_expr)
            if held is None or held.member.form != "struct":
                return None
            for field in held.member.fields:
                if field.name == node.member:
                    return held.field(field)
        if isinstance(node, ArrayAccessNode):
            held = self.held(node.array_expr)
            if held is None or held.member.form not in ("struct", "rows"):
                return None
            place = held.register(self.rewrite(node.index_expr))
            if held.member.form == "rows":
                return _Held(place, held.member.row)
            return _Held(place, replace(held.member, count=None))
        return None

    def whole(self, held):
        """The value of ``held``, which reads its place once per field and element that needs converting."""
        if held.converted_elements() > _WHOLE_READ:
            self.refuse(
                f"resource: constant block member '{held.member.name}' is read as a whole array of more than "
                f"{_WHOLE_READ} elements; the rust-gpu output holds it in another layout and converts each element"
            )
            return held.place
        repeated = held.member.form in ("registers", "struct", "rows")
        if repeated and not is_pure(held.place):
            self.refuse_repeated(held)
        return held.value()

    def refuse_repeated(self, held):
        self.refuse(
            f"resource: constant block member '{held.member.name}' is indexed by an expression with side "
            "effects, which the rust-gpu output would evaluate more than once"
        )

    def element_read(self, held, index):
        if held.member.registers > 1 and held.member.count is not None:
            if not is_pure(index):
                self.refuse_repeated(held)
        return held.element(index)

    def rewrite(self, node):
        if node is None:
            return node
        held = self.held(node)
        if held is not None:
            return self.whole(held)
        if isinstance(node, ArrayAccessNode):
            held = self.held(node.array_expr)
            if held is not None and held.member.form == "registers":
                member = held.member
                if member.count is not None or not member.matrix[1]:
                    return self.element_read(held, self.rewrite(node.index_expr))
        for field, key in list(child_slots(node)):
            if isinstance(node, FunctionCallNode) and field == "function":
                continue
            child = get_child(node, field, key)
            new = self.rewrite(child)
            if new is not child:
                set_child(node, field, key, new)
        return node


# Program ----------------------------------------------------------------------------------------------------------
def _functions(ast):
    for function in getattr(ast, "functions", None) or []:
        if isinstance(function, FunctionNode):
            yield function
    for stage in program_stages(ast):
        for function in getattr(stage, "local_functions", None) or []:
            if isinstance(function, FunctionNode):
                yield function
        entry = getattr(stage, "entry_point", None)
        if isinstance(entry, FunctionNode):
            yield entry


def _taken_names(ast, referenced):
    names = set(referenced)
    for struct in _structs(ast).values():
        names.add(struct.name)
    for function in _functions(ast):
        names.add(function.name)
    for node in getattr(ast, "global_variables", None) or []:
        names.add(getattr(node, "name", None))
    for stage in program_stages(ast):
        for node in getattr(stage, "local_variables", None) or []:
            names.add(getattr(node, "name", None))
    # A block's own name names no value or type in CrossGL, so its struct may take it.
    for cbuffer in getattr(ast, "cbuffers", None) or []:
        names.update(member.name for member in _members(cbuffer))
    for stage in program_stages(ast):
        for cbuffer in getattr(stage, "local_cbuffers", None) or []:
            names.update(member.name for member in _members(cbuffer))
    names.discard(None)
    return names


def _fresh(base, taken):
    name = base
    suffix = 0
    while name in taken:
        suffix += 1
        name = f"{base}_{suffix}" if suffix > 1 else f"{base}_block"
    taken.add(name)
    return name


def _snake(name):
    out = []
    for index, char in enumerate(name):
        if (
            char.isupper()
            and index
            and (name[index - 1].islower() or name[index - 1].isdigit())
        ):
            out.append("_")
        out.append(char.lower())
    return "".join(out)


def _binding_attributes(cbuffer):
    return [
        attribute
        for attribute in getattr(cbuffer, "attributes", None) or []
        if str(getattr(attribute, "name", "")).lower() != BUFFER_LAYOUT_ATTRIBUTE
    ]


def _displaced_uniforms(ast, constants):
    """Turn each ``uniform Params params;`` whose Rust structure has other offsets than std140 into a block.

    The block holds the value as its only member, at offset 0, so its bytes are the same.
    """
    structs = _structs(ast)
    for owner, field in [(ast, "global_variables")] + [
        (stage, "local_variables") for stage in program_stages(ast)
    ]:
        for variable in list(getattr(owner, field, None) or []):
            kind = getattr(variable, "var_type", None)
            if "uniform" not in (getattr(variable, "qualifiers", None) or []) or (
                getattr(kind, "name", None) not in structs
            ):
                continue
            name = f"{kind.name}Block"
            while name in structs:
                name += "_"
            block = StructNode(
                name,
                [StructMemberNode(variable.name, clone(kind))],
                attributes=list(getattr(variable, "attributes", None) or []),
            )
            try:
                member = _Planner(ast, constants, set()).block(block)[0]
            except _Unplaced:
                continue
            if member.form == "direct":
                continue
            getattr(owner, field).remove(variable)
            blocks = "cbuffers" if owner is ast else "local_cbuffers"
            setattr(owner, blocks, [*(getattr(owner, blocks, None) or []), block])
            yield owner, blocks, block


def lower_rust_gpu_constant_blocks(generator, ast) -> None:
    """Declare each constant block of ``ast`` as a struct and a ``uniform`` variable, and read members through it.

    A block the struct cannot hold is refused through ``generator.refuse_lowering`` and dropped from the program.
    """
    owners = [(ast, "cbuffers")] + [
        (stage, "local_cbuffers") for stage in program_stages(ast)
    ]
    blocks = [
        (owner, attribute, cbuffer)
        for owner, attribute in owners
        for cbuffer in list(getattr(owner, attribute, None) or [])
        if isinstance(cbuffer, StructNode)
    ]
    constants = rust_integer_constants(ast)
    values = list(_displaced_uniforms(ast, constants))
    blocks += values
    if not blocks:
        return
    from .rust_resource_bindings import referenced_identifier_names

    taken = _taken_names(ast, referenced_identifier_names(ast))
    taken -= {
        member.name for _owner, _name, block in values for member in block.members
    }
    planner = _Planner(ast, constants, taken)
    sentinels = {}
    declarations, declared = [], {}
    for owner, attribute, cbuffer in blocks:
        try:
            planned = planner.block(cbuffer)
            fields = _fields(planned)
        except _Unplaced as reason:
            generator.refuse_lowering(
                f"resource: constant block '{cbuffer.name}': {reason}"
            )
            continue
        # A block that two stages declare alike is one resource, so both bind the same variable.
        bound = [(a.name, a.arguments) for a in _binding_attributes(cbuffer)]
        shared = repr((cbuffer.name, planned, bound))
        names = declared.get(shared)
        is_first = names is None or owner is ast
        if is_first:
            names = _fresh(cbuffer.name, taken), _fresh(_snake(cbuffer.name), taken)
            declared[shared] = names
        struct_name, variable_name = names
        generator.rust_entry_resources.alias(cbuffer.name, variable_name)
        struct = StructNode(
            struct_name,
            [StructMemberNode(name, field_type) for name, field_type in fields],
        )
        variable = VariableNode(
            variable_name,
            NamedType(struct_name),
            attributes=[
                AttributeNode(a.name, list(a.arguments or []))
                for a in _binding_attributes(cbuffer)
            ],
            qualifiers=["uniform"],
        )
        setattr(variable, CONSTANT_BLOCK_FLAG, struct_name)
        for member in planned:
            sentinels[(id(cbuffer), member.name)] = _Sentinel(variable_name, member)
        declarations.append((owner, struct if is_first else None, variable))
    finder = _MemberReads(ast, sentinels)
    finder.run_program()
    rewriter = _Rewriter(finder.found, generator.refuse_lowering)
    for function in _functions(ast):
        rewriter.rewrite(function.body)
    ast.structs = [*(getattr(ast, "structs", None) or []), *planner.held.values()]
    for owner, struct, variable in declarations:
        if struct is not None:
            ast.structs = list(getattr(ast, "structs", None) or []) + [struct]
        target = "global_variables" if owner is ast else "local_variables"
        setattr(owner, target, [variable] + list(getattr(owner, target, None) or []))
    for owner, attribute, _cbuffer in blocks:
        setattr(owner, attribute, [])
