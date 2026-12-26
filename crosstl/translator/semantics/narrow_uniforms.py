"""Uniform blocks with 8- and 16-bit members, read from the 32-bit words that hold them.

GLSL, SPIR-V and Slang place a ``float16_t`` or ``uint8_t`` member of a uniform block at two- and one-byte steps
(GL_EXT_shader_16bit_storage; Vulkan 1.3 section 15.6.4). SPIR-V, WGSL and Slang output declared such a member with
32 bits, so every member after the first came from the wrong bytes of the host's block.

:func:`read_narrow_uniforms` declares the block as ``uvec4 words[N]``, which every layout places alike, and builds
each read of a member from the words at the offsets the block's own rules give it::

    uniform U { float16_t a; float16_t b; vec3 c; }     cbuffer U { uvec4 U_words[2]; }
    ... b ... c                                         ... float16_t(unpackHalf2x16(U_words[0].x >> 16u).x)

rust-gpu checks a uniform block by the rules of Vulkan 1.3 section 15.6.4, where a structure or an array starts at a
multiple of 16 bytes and the next member starts at one as well. A block in C's layout breaks them, so Rust output reads
such a block from words too, whatever its members are.

A Metal constant structure is read by :mod:`.constant_block_bytes`, and storage buffers keep the layout the runtime
binding manifest reports (:mod:`.narrow_storage`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace

from .. import ast as A
from ..codegen.buffer_member_layout import (
    member_explicit_offset,
    member_is_packed,
    member_is_row_major,
)
from ..codegen.glsl_block_layout import (
    METAL_LAYOUT,
    STD140_LAYOUT,
    STD430_LAYOUT,
    block_matrix_vector_stride,
    block_struct_placements,
    crossgl_struct_layout_type,
    crossgl_type_node_layout_type,
    declared_buffer_layout,
    layout_array_stride,
    layout_struct_placements,
    member_explicit_alignment,
)
from ..codegen.glsl_hlsl_cbuffer import layout_scalar_offsets
from ..codegen.hlsl_buffer_layout import (
    BYTE_BOOL,
    HLSL_CBUFFER_LAYOUT,
    NARROW_SCALARS,
    HlslLayoutError,
    HlslLayoutType,
    cbuffer_matrix_vector_stride,
    cbuffer_struct_placements,
    oriented_matrix_type,
    scalar_type,
    vector_type,
    with_byte_booleans,
)
from ..codegen.hlsl_entry_arguments import entry_argument_owners
from ..codegen.push_constant_blocks import is_push_constant
from .bfloat16 import bfloat16_type
from .compute_entry_values import _global_names, _unique
from .constant_buffers import constant_buffer_element
from .half_matrices import matrix_shape
from .hub_types import iter_structs, type_from_node
from .rewrite import call, child_slots, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["TARGETS", "read_narrow_uniforms"]

TARGETS = frozenset({"rust", "slang", "spirv", "vulkan", "wgsl"})
# Targets whose generators refuse a constant block with a one-byte ``bool``.
_WITHOUT_BYTE_BOOLS = frozenset({"rust", "slang", "wgsl"})
# Sources whose 16-bit uniform members Slang declares as they are.
_SLANG_SPELLS = frozenset({"slang", "hlsl", "directx"})
_BFLOAT16 = "bfloat16"
_NARROW = {
    **{name: kind_bits for kind_bits, name in NARROW_SCALARS.items()},
    _BFLOAT16: (_BFLOAT16, 16),
}
_SCALAR_NAMES = {
    "int8": "int8_t",
    "uint8": "uint8_t",
    "int16": "int16_t",
    "uint16": "uint16_t",
    "float16": "float16_t",
    _BFLOAT16: _BFLOAT16,
    "long": "int64_t",
    "ulong": "uint64_t",
}
_VECTOR_NAMES = {
    "bool": "bvec",
    BYTE_BOOL: "bvec",
    "int": "ivec",
    "uint": "uvec",
    "float": "vec",
    "double": "dvec",
    "int8": "i8vec",
    "uint8": "u8vec",
    "int16": "i16vec",
    "uint16": "u16vec",
    "float16": "f16vec",
    _BFLOAT16: "bfloat16vec",
    "long": "i64vec",
    "ulong": "u64vec",
}
_MATRIX_NAMES = {"float": "mat", "double": "dmat", "float16": "f16mat"}
_READ = "narrow_block_words"
_LANES = {
    letter: index for names in ("xyzw", "rgba") for index, letter in enumerate(names)
}
# HLSL's names of types that take 32 bits unless DXC compiles with -enable-16bit-types.
_HLSL_RELAXED = ("half", "min")


@dataclass(frozen=True)
class _Place:
    """A value in a block: its layout type, its fixed byte offset, and ``(index, bytes per step)`` terms."""

    block: _Block
    layout_type: HlslLayoutType
    byte: int = 0
    terms: tuple = ()
    lane_stride: int = 0  # The distance of a vector's components where it is a column of a row-major matrix.


@dataclass(frozen=True, eq=False)
class _BlockArray:
    """An array of constant buffers: ``member`` holds the words of each."""

    member: str
    layout: str
    layout_type: HlslLayoutType


@dataclass(frozen=True, eq=False)
class _Block:
    words: object  # The expression of the block's words.
    layout: str


def _layout_ready(type_node, row_major=False):
    """``type_node`` with its 8- and 16-bit scalars, vectors and matrices replaced by their layout."""
    if isinstance(type_node, A.ArrayType):
        element = _layout_ready(type_node.element_type, row_major)
        if element is type_node.element_type:
            return type_node
        return A.ArrayType(element, type_node.size)
    shape = matrix_shape(type_node)
    if shape is not None:
        return oriented_matrix_type("float16", *shape, row_major)
    value = bfloat16_type(type_node)
    scalar = _BFLOAT16 if value else None
    if value is None:
        value = type_from_node(type_node)
        scalar = NARROW_SCALARS.get((value.kind, value.bits)) if value else None
    if scalar is None:
        return type_node
    return scalar_type(scalar) if value.lanes == 1 else vector_type(scalar, value.lanes)


def _members(node):
    return [
        (
            member.name,
            _layout_ready(
                getattr(member, "member_type", None), member_is_row_major(member)
            ),
            member_is_row_major(member),
            member_explicit_offset(member),
            member_explicit_alignment(member),
            member_is_packed(member),
        )
        for member in getattr(node, "members", None) or []
        if isinstance(member, A.StructMemberNode)
    ]


def _is_narrow(layout_type):
    if layout_type.kind == "array":
        return _is_narrow(layout_type.element)
    if layout_type.kind == "struct":
        return any(_is_narrow(member) for _name, member in layout_type.members)
    return layout_type.scalar in _NARROW or layout_type.scalar == BYTE_BOOL


def _stored(layout_type, layout, target):
    """``layout_type`` as ``layout`` stores it, or ``None`` where the generator of ``target`` reads it by itself.

    A ``bool`` takes one byte in MSL's layout. SPIR-V output reads such a flag itself where it is the only narrow value.
    """
    narrow = _is_narrow(layout_type)
    if layout == METAL_LAYOUT and (narrow or target in _WITHOUT_BYTE_BOOLS):
        layout_type = with_byte_booleans(layout_type) or layout_type
    if narrow or _is_narrow(layout_type):
        return layout_type
    if (
        target == "rust"
        and layout == METAL_LAYOUT
        and _breaks_uniform_rules(layout_type)
    ):
        return layout_type
    return None


def _breaks_uniform_rules(layout_type, start=0):
    """Whether ``layout_type``, in MSL's layout, breaks the rules of a uniform block.

    A structure or an array starts at a multiple of 16 bytes, and a vector does not cross one.
    """
    placements, _size = layout_struct_placements(layout_type, METAL_LAYOUT)
    free = 0  # The first byte that the member before leaves to the next one.
    for placement in placements:
        offset, inner = start + placement.offset, placement.layout_type
        if offset < free:
            return True
        if inner.kind == "vector":
            last = max(layout_scalar_offsets(inner, METAL_LAYOUT, offset))
            if offset // 16 != last // 16:
                return True
        while inner.kind == "array":
            if offset % 16 or layout_array_stride(inner, METAL_LAYOUT) % 16:
                return True
            inner = inner.element
        if inner.kind == "struct" and (
            offset % 16 or _breaks_uniform_rules(inner, offset)
        ):
            return True
        if placement.layout_type.kind in ("array", "struct"):
            end = max(
                layout_scalar_offsets(placement.layout_type, METAL_LAYOUT, offset)
            )
            free = (end // 16 + 1) * 16
    return False


def _spells_relaxed(type_node, structs, seen=()):
    """Whether an HLSL type names a scalar whose size depends on DXC's options."""
    if isinstance(type_node, A.ArrayType):
        return _spells_relaxed(type_node.element_type, structs, seen)
    name = str(getattr(type_node, "name", "") or "")
    if isinstance(type_node, A.VectorType):
        return _spells_relaxed(type_node.element_type, structs, seen)
    held = constant_buffer_element(type_node)
    if held is not None:
        return _spells_relaxed(held, structs, seen)
    if name in structs and name not in seen:
        return any(
            _spells_relaxed(member.member_type, structs, (*seen, name))
            for member in structs[name].members
            if isinstance(member, A.StructMemberNode)
        )
    return name.startswith(_HLSL_RELAXED)


def _rules(node):
    declared = declared_buffer_layout(getattr(node, "attributes", None))
    if declared is not None:
        return declared
    return STD430_LAYOUT if is_push_constant(node) else STD140_LAYOUT


class _Reader:
    """Builds the reads of one program's blocks."""

    def __init__(self, structs):
        self.structs = structs

    def struct_members(self, name):
        struct = self.structs.get(name)
        return None if struct is None else _members(struct)

    def word(self, place, byte):
        """``(the 32-bit word that holds byte ``byte`` past ``place``, how far its bits are from the low end)``."""
        byte += place.byte
        words = copy.deepcopy(place.block.words)
        if all(step % 16 == 0 for _index, step in place.terms):
            index = _offset(place.terms, 16, byte // 16)
            lane = A.MemberAccessNode(
                A.ArrayAccessNode(words, index), "xyzw"[byte % 16 // 4]
            )
            return lane, _uint(byte % 4 * 8)
        if all(step % 4 == 0 for _index, step in place.terms):
            index, shift = _offset(place.terms, 4, byte // 4), _uint(byte % 4 * 8)
        else:
            start = _offset(place.terms, 1, byte)
            index = A.BinaryOpNode(start, ">>", _uint(2))
            shift = A.BinaryOpNode(
                A.BinaryOpNode(copy.deepcopy(start), "&", _uint(3)), "*", _uint(8)
            )
        row = A.ArrayAccessNode(words, A.BinaryOpNode(index, "/", _uint(4)))
        lane = A.BinaryOpNode(copy.deepcopy(index), "%", _uint(4))
        return A.ArrayAccessNode(row, lane), shift

    def scalar(self, place, scalar, byte):
        word, shift = self.word(place, byte)
        if scalar in _NARROW:
            kind, bits = _NARROW[scalar]
            if kind == _BFLOAT16:
                return self._bfloat16(word, shift)
            if getattr(shift, "value", None) != 0:
                word = A.BinaryOpNode(word, ">>", shift)
            if kind == "f":
                half = A.MemberAccessNode(call("unpackHalf2x16", [word]), "x")
                return call("float16_t", [half])
            if kind == "u":
                bits_of = A.BinaryOpNode(word, "&", _uint((1 << bits) - 1))
                return call(_SCALAR_NAMES[scalar], [bits_of])
            distance = _uint(32 - bits)
            top = A.BinaryOpNode(word, "<<", distance)
            signed = A.BinaryOpNode(call("int", [top]), ">>", copy.deepcopy(distance))
            return call(_SCALAR_NAMES[scalar], [signed])
        if scalar == "uint":
            return word
        if scalar == "int":
            return call("int", [word])
        if scalar == "float":
            return call("uintBitsToFloat", [word])
        if scalar == BYTE_BOOL:
            if getattr(shift, "value", None) != 0:
                word = A.BinaryOpNode(word, ">>", shift)
            return A.BinaryOpNode(A.BinaryOpNode(word, "&", _uint(255)), "!=", _uint(0))
        if scalar == "bool":
            return A.BinaryOpNode(word, "!=", _uint(0))
        high, _shift = self.word(place, byte + 4)
        if scalar == "double":
            return call("packDouble2x32", [call("uvec2", [word, high])])
        joined = A.BinaryOpNode(
            A.BinaryOpNode(call("uint64_t", [high]), "<<", _uint(32)),
            "|",
            call("uint64_t", [word]),
        )
        return joined if scalar == "ulong" else call("int64_t", [joined])

    def _bfloat16(self, word, shift):
        """The bfloat16 value ``shift`` bits into ``word``: the high half of a binary32 number."""
        if getattr(shift, "value", None) == 16:
            high = A.BinaryOpNode(word, "&", _uint(0xFFFF0000))
        else:
            low = (
                A.BinaryOpNode(word, ">>", shift)
                if getattr(shift, "value", None) != 0
                else word
            )
            high = A.BinaryOpNode(low, "<<", _uint(16))
        return call(_BFLOAT16, [call("uintBitsToFloat", [high])])

    def value(self, place):
        """The whole value at ``place``."""
        layout_type, kind = place.layout_type, place.layout_type.kind
        if kind == "scalar":
            return self.scalar(place, layout_type.scalar, 0)
        if kind == "vector":
            step = place.lane_stride or layout_type.scalar_size
            lanes = [
                self.scalar(place, layout_type.scalar, lane * step)
                for lane in range(layout_type.components)
            ]
            return call(f"{_VECTOR_NAMES[layout_type.scalar]}{len(lanes)}", lanes)
        if kind == "matrix":
            columns = (
                layout_type.components
                if layout_type.row_major
                else layout_type.registers
            )
            rows = (
                layout_type.registers
                if layout_type.row_major
                else layout_type.components
            )
            values = [self.value(self.column(place, _uint(n))) for n in range(columns)]
            prefix = _MATRIX_NAMES[layout_type.scalar]
            size = columns if columns == rows else f"{columns}x{rows}"
            return call(f"{prefix}{size}", values)
        if kind == "array":
            elements = [
                self.value(self.element(place, _uint(n)))
                for n in range(layout_type.count)
            ]
            return A.ArrayLiteralNode(elements)
        return call(
            layout_type.struct_name,
            [
                self.value(self.member(place, name))
                for name, _type in layout_type.members
            ],
        )

    def moved(self, place, layout_type, index, step, **changes):
        value = _constant(index)
        place = replace(place, layout_type=layout_type, **changes)
        if value is not None:
            return replace(place, byte=place.byte + value * step)
        return replace(place, terms=(*place.terms, (index, step)))

    def column(self, place, index):
        matrix, layout = place.layout_type, place.block.layout
        stride = (
            cbuffer_matrix_vector_stride(matrix)
            if layout == HLSL_CBUFFER_LAYOUT
            else block_matrix_vector_stride(matrix, layout)
        )
        if not matrix.row_major:
            column = vector_type(matrix.scalar, matrix.components)
            return self.moved(place, column, index, stride)
        column = vector_type(matrix.scalar, matrix.registers)
        return self.moved(place, column, index, matrix.scalar_size, lane_stride=stride)

    def lane(self, place, index):
        vector = place.layout_type
        step = place.lane_stride or vector.scalar_size
        return self.moved(place, scalar_type(vector.scalar), index, step, lane_stride=0)

    def element(self, place, index):
        stride = layout_array_stride(place.layout_type, place.block.layout)
        return self.moved(place, place.layout_type.element, index, stride)

    def member(self, place, name):
        placements, _size = layout_struct_placements(
            place.layout_type, place.block.layout
        )
        for placement in placements:
            if placement.name == name:
                return replace(
                    place,
                    layout_type=placement.layout_type,
                    byte=place.byte + placement.offset,
                )
        return None


def _read_name(name):
    """The name of a constant buffer whose words are read, which is not a read of the value it held."""
    node = A.IdentifierNode(name)
    setattr(node, _READ, True)
    return node


def _uint(value):
    return A.LiteralNode(int(value), A.PrimitiveType("uint"))


def _constant(node):
    value = getattr(node, "value", None) if isinstance(node, A.LiteralNode) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _offset(terms, unit, start):
    """``start`` plus the steps of ``terms`` in ``unit`` bytes."""
    total = _uint(start) if start or not terms else None
    for index, step in terms:
        term = call("uint", [copy.deepcopy(index)])
        if step != unit:
            term = A.BinaryOpNode(term, "*", _uint(step // unit))
        total = term if total is None else A.BinaryOpNode(term, "+", total)
    return total


class _Rewriter(ScopedWalker):
    """Replaces every read of the blocks' members where the name is not hidden by a declaration."""

    def __init__(self, program, members, reader):
        super().__init__(program)
        # Name -> the place of the member and the type it was declared with, which tells it from a local.
        self.members, self.reader = members, reader
        self.of_kernels = (
            {}
        )  # The same for the arguments of each kernel. Two kernels may use one name.

    def run(self, function, stage):
        shared, own = self.members, self.of_kernels.get(function.name, {})
        self.members = {**shared, **own}
        self.scope.push()
        for name, (_place, declared) in own.items():
            self.scope.declare(name, declared)
        super().run(function, stage)
        self.scope.pop()
        self.members = shared

    def _walk(self, node):
        if isinstance(node, A.ASTNode) and not isinstance(
            node, (A.FunctionNode, A.StructNode)
        ):
            for field, key in list(child_slots(node)):
                child = get_child(node, field, key)
                if self.place(child) is None:
                    continue
                self._indices(child)
                set_child(node, field, key, self.reader.value(self.place(child)))
        super()._walk(node)

    def _indices(self, node):
        """Rewrite the reads inside the subscripts of an access chain."""
        while isinstance(node, (A.MemberAccessNode, A.ArrayAccessNode)):
            if isinstance(node, A.ArrayAccessNode):
                holder = A.ExpressionStatementNode(node.index_expr)
                self._walk(holder)
                set_child(node, "index_expr", None, holder.expression)
                node = node.array_expr
            else:
                node = node.object_expr

    def place(self, node):
        """The :class:`_Place` an expression reads, or ``None``."""
        if isinstance(node, A.IdentifierNode):
            if getattr(node, _READ, False):
                return None
            place, declared = self.members.get(node.name, (None, None))
            if self.scope.lookup(node.name) is not declared:
                return None
            return place if isinstance(place, _Place) else None
        if isinstance(node, A.MemberAccessNode):
            base, member = self.place(node.object_expr), node.member
            if base is None:
                return None
            if base.layout_type.kind == "struct":
                return self.reader.member(base, member)
            if base.layout_type.kind == "vector" and member in _LANES:
                return self.reader.lane(base, _uint(_LANES[member]))
            return None
        if isinstance(node, A.ArrayAccessNode) and is_pure(node.index_expr):
            place = self.block_of_several(node)
            if place is not None:
                return place
            base = self.place(node.array_expr)
            kind = base.layout_type.kind if base is not None else None
            part = {
                "array": self.reader.element,
                "matrix": self.reader.column,
                "vector": self.reader.lane,
            }.get(kind)
            return part(base, node.index_expr) if part else None
        return None

    def block_of_several(self, node):
        """The place of ``blocks[index]``, one of an array of constant buffers."""
        if getattr(node.array_expr, _READ, False):
            return None
        name = getattr(node.array_expr, "name", None)
        found, declared = self.members.get(name, (None, None))
        if (
            not isinstance(found, _BlockArray)
            or self.scope.lookup(name) is not declared
        ):
            return None
        block = A.ArrayAccessNode(_read_name(name), copy.deepcopy(node.index_expr))
        words = A.MemberAccessNode(block, found.member)
        return _Place(_Block(words, found.layout), found.layout_type)


def _words_type(end):
    row = A.VectorType(A.PrimitiveType("uint"), 4)
    return A.ArrayType(row, end // 16 + 1)


def _last_byte(layout_type, layout, start=0):
    return max(layout_scalar_offsets(layout_type, layout, start))


def _without_layout(attributes):
    return [
        attribute
        for attribute in attributes or []
        if str(getattr(attribute, "name", "")).lower() != "buffer_layout"
    ]


def _read_block(node, reader, taken, target):
    """Declare the block ``node`` as words, and return its members' places, or ``None`` to leave it alone."""
    layout = _rules(node)

    try:
        layout_type = crossgl_struct_layout_type(
            node.name, _members(node), reader.struct_members, (node.name,)
        )
        layout_type = _stored(layout_type, layout, target)
        if layout_type is None:
            return None
        if layout == HLSL_CBUFFER_LAYOUT:
            placements, _size = cbuffer_struct_placements(layout_type)
        else:
            placements, _size = block_struct_placements(layout_type, layout, root=True)
        end = max(
            _last_byte(placement.layout_type, layout, placement.offset)
            for placement in placements
        )
    except HlslLayoutError:
        # A layout nothing here computes is left to the generator and its own diagnostics.
        return None
    words = _unique(f"{node.name}_words", taken)
    taken.add(words)
    block = _Block(A.IdentifierNode(words), layout)
    declared = {member.name: member.member_type for member in node.members}
    places = {
        placement.name: (
            _Place(block, placement.layout_type, placement.offset),
            declared[placement.name],
        )
        for placement in placements
    }
    node.members = [A.StructMemberNode(words, _words_type(end))]
    node.attributes = _without_layout(node.attributes)
    return places


def _read_constant_buffer(node, reader, taken, program, target):
    """:func:`_read_block` for ``ConstantBuffer<T> node`` or an array of them, whose words are in a structure."""
    declared = node.var_type
    several = isinstance(declared, A.ArrayType)
    held = constant_buffer_element(declared.element_type if several else declared)
    if held is None:
        return None
    layout = _rules(node)
    try:
        layout_type = crossgl_type_node_layout_type(
            _layout_ready(held), reader.struct_members
        )
        layout_type = _stored(layout_type, layout, target)
        if layout_type is None:
            return None
        end = _last_byte(layout_type, layout)
    except HlslLayoutError:
        return None
    struct = _unique(f"{node.name}_block_words", taken)
    taken.add(struct)
    program.structs.append(
        A.StructNode(struct, [A.StructMemberNode("words", _words_type(end))])
    )
    replaced = A.NamedType("ConstantBuffer", [A.NamedType(struct)])
    node.var_type = A.ArrayType(replaced, declared.size) if several else replaced
    node.attributes = _without_layout(node.attributes)
    if several:
        return {node.name: (_BlockArray("words", layout, layout_type), declared)}
    words = A.MemberAccessNode(_read_name(node.name), "words")
    return {node.name: (_Place(_Block(words, layout), layout_type), declared)}


def read_narrow_uniforms(program, target, source="") -> int:
    """Read the uniform blocks of ``program`` with 8- or 16-bit members from words; returns how many."""
    target, source = str(target or "").lower(), str(source or "").lower()
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    if target == "slang" and source in _SLANG_SPELLS:
        return 0
    structs = {struct.name: struct for struct in iter_structs(program)}
    reader, members, count = _Reader(structs), {}, 0
    blocks = [
        *(getattr(program, "cbuffers", None) or []),
        *(
            block
            for stage in program_stages(program)
            for block in getattr(stage, "local_cbuffers", None) or []
        ),
    ]
    rewriter = _Rewriter(program, members, reader)
    taken = _global_names(program)
    for block in blocks:
        if source in ("hlsl", "directx") and any(
            _spells_relaxed(member.member_type, structs) for member in block.members
        ):
            continue
        if (
            target == "slang"
            and is_push_constant(block)
            and _rules(block) == STD430_LAYOUT
        ):
            continue  # slangc's own layout of a push constant
        places = _read_block(block, reader, taken, target)
        if places is not None:
            kernels = entry_argument_owners(block)
            for kernel in kernels:
                rewriter.of_kernels.setdefault(kernel, {}).update(places)
            if not kernels:
                members.update(places)
            count += 1
    for variable in getattr(program, "global_variables", None) or []:
        if source in ("hlsl", "directx") and _spells_relaxed(
            variable.var_type, structs
        ):
            continue
        places = _read_constant_buffer(variable, reader, taken, program, target)
        if places is not None:
            members.update(places)
            count += 1
    if count:
        rewriter.run_program()
    return count
