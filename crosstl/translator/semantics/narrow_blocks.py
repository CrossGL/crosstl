"""Storage blocks with 8- and 16-bit members that keep the source's bytes, on targets without such storage.

GLSL gives a buffer as a block, a variable of a structure type marked ``@glsl_buffer_block``: ``buffer B { uint16_t n;
uint8_t flags[2]; uint16_t ids[]; } b;`` (GLSL 4.60 section 4.3.9, GL_EXT_shader_16bit_storage). OpenGL, SPIR-V and WGSL
output widen its narrow members to 32 bits. With ``narrow_buffer_layout="source"`` (:mod:`.narrow_storage`)
:func:`keep_block_bytes` declares the block as a buffer of ``uint`` words and rewrites its accesses, as
:mod:`.block_words` does for whole words, into reads and writes of the bits at the byte offsets of its layout. An array
of blocks becomes an array of such buffers.

HLSL and Slang output write a block as a byte-address buffer, which keeps the bytes as it is.
"""

from __future__ import annotations

from .. import ast as A
from .block_words import (
    _ATTRIBUTE,
    _BlockLengths,
    _BlockShapes,
    _total,
    plan_block,
    rewrite_blocks,
)
from .device_private_globals import _make_names_unique
from .hub_types import buffer_value_type, iter_functions, iter_structs
from .narrow_storage import _ByteRewriter, _ByteShapes, _needs_words, _scaled
from .structured_layouts import (
    StructuredLayoutUnsupportedError,
    _literal,
    _matrix_spelling,
    _product,
)

__all__ = ["keep_block_bytes"]

_BYTE_ADDRESS_TARGETS = frozenset({"directx", "hlsl", "slang"})


class _ByteBlockShapes(_BlockShapes, _ByteShapes):
    """The shapes of the members of blocks, with offsets in bytes. A ``bool`` of a block takes 32 bits."""


class _ByteBlockRewriter(_BlockLengths, _ByteRewriter):
    """Rewrites ``v[0].m`` of a block ``v`` as the bits at the byte offset of ``m``."""

    @staticmethod
    def aligned(place):
        # The block starts at a whole word, whatever its own size is.
        return not any(size % 4 for _expression, size in place.terms)

    def base(self, place, rewritten_index, rewritten_terms):
        unit = 4 if self.aligned(place) else 1
        terms = [
            _scaled(term, size // unit)
            for term, (_original, size) in zip(rewritten_terms, place.terms)
        ]
        return _total(terms, place.offset // unit)

    def length(self, words, place):
        size = _product(words, _literal(4))
        left = A.BinaryOpNode(size, "-", _literal(place.offset))
        return A.BinaryOpNode(left, "/", _literal(place.shape.element.stride))


def _block_layout(variable):
    """The layout that ``variable`` declares as a storage block, or ``None`` for another variable."""
    for attribute in getattr(variable, "attributes", None) or []:
        if attribute.name == _ATTRIBUTE:
            named = [getattr(a, "name", None) for a in attribute.arguments or []]
            return str(named[0] if named else "std430").lower()
    return None


def _holds_narrow_values(type_node, structs, seen=()):
    """Whether a value of ``type_node`` holds an 8- or 16-bit number, also where its layout is unknown."""
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    value = buffer_value_type(type_node)
    if value is not None:
        return value.bits in (8, 16) and value.kind != "b"
    name = getattr(type_node, "name", None)
    if name in structs and name not in seen:
        return any(
            _holds_narrow_values(member.member_type, structs, (*seen, name))
            for member in getattr(structs[name], "members", None) or []
        )
    matrix = _matrix_spelling(name)
    return matrix is not None and matrix[2] == 16


def keep_block_bytes(program, target) -> int:
    """Store the blocks of ``program`` with 8- or 16-bit members as words in the layout they declare; returns how
    many."""
    if target in _BYTE_ADDRESS_TARGETS:
        return 0
    structs = {struct.name: struct for struct in iter_structs(program)}
    shapes, found = {}, []
    for variable in getattr(program, "global_variables", None) or []:
        layout = _block_layout(variable)
        declared = getattr(variable, "var_type", None)
        array = isinstance(declared, A.ArrayType)
        struct = structs.get(
            getattr(declared.element_type if array else declared, "name", None)
        )
        if layout is None or not getattr(struct, "members", None):
            continue
        if layout not in shapes:
            shapes[layout] = _ByteBlockShapes(program, layout)
        try:
            shape = shapes[layout].block(struct)
        except StructuredLayoutUnsupportedError:
            if not _holds_narrow_values(A.NamedType(struct.name), structs):
                continue
            raise
        if not _needs_words(shape, target):
            continue
        if not shape.lowerable:
            raise StructuredLayoutUnsupportedError(
                f"storage block {struct.name}: it holds 8- or 16-bit members, which {target} output stores in 32-bit "
                "words, beside a value that cannot be split into words",
                target=target,
            )
        found.append((variable, struct, shape, array))
    if not found:
        return 0
    _make_names_unique(program, list(iter_functions(program)), [f[0] for f in found])
    plans = {found_block[0].name: plan_block(*found_block) for found_block in found}
    return rewrite_blocks(program, target, plans, _ByteBlockRewriter)
