"""Buffers whose elements a target cannot declare, which hold words instead.

``RWStructuredBuffer<Log>`` takes elements of at most 2048 bytes (D3D11_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES), and
DXC's validator rejects a larger one. A ``device Log*`` in Metal has no such limit: PyTorch's kernels report errors
through a structure of 15 KB. HLSL output declares such a buffer as ``uint`` words, as :mod:`.memory_views` writes the
memory that pointers to several types reach, with every member at the byte the source's layout gives it.

The same goes for elements with a union that no vector of words can stand for (:mod:`..codegen.union_layout`), such as
the 16 bytes of ``union { float f[4]; half h[8]; }``, which are aligned to 4 in C. Only languages with unions of their
own declare it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import program_function_nodes
from ..codegen.union_layout import WORD_STORAGE_SIZES, has_word_storage, union_size
from .hub_types import iter_structs
from .memory_places import Buffer, storage_buffer
from .memory_views import ViewWords, _ViewError, layout_rules, packs_vectors

__all__ = ["ELEMENT_LIMIT", "has_large_elements", "large_buffers"]

ELEMENT_LIMIT = 2048
_TARGETS = frozenset({"directx", "hlsl"})
# These languages have the limit too, or lay their blocks out in passes of their own.
_LIMITED_SOURCES = frozenset({"directx", "hlsl", "slang"})
# These have unions.
_UNION_TARGETS = frozenset({"metal", "cuda", "hip", "opencl"})


def has_large_elements(program, target, source) -> bool:
    """Whether ``program`` binds a buffer that ``target`` has to declare as words."""
    if not (_is_limited(target, source) or _has_open_unions(program, target)):
        return False
    buffers = [
        storage_buffer(declaration, "var_type")
        for declaration in getattr(program, "global_variables", None) or []
    ]
    for function in program_function_nodes(program):
        buffers += [
            storage_buffer(parameter, "param_type", True)
            for parameter in function.parameters or []
            if getattr(parameter, "attributes", None)
        ]
    views = ViewWords(program, layout_rules(source), packs_vectors(source))
    return any(
        _needs_words(views, buffer, _is_limited(target, source))
        for buffer in buffers
        if buffer is not None
    )


def large_buffers(lowering, source):
    """The memory keys of the buffers of ``lowering`` that are declared as words for their elements."""
    views = lowering.views
    limited = _is_limited(lowering.target, source) and views.rules != "hlsl"
    if not (limited or _has_open_unions(lowering.program, lowering.target)):
        return []
    keys = [
        (None, name)
        for name, declared in lowering.globals.items()
        if _needs_words(views, declared, limited)
    ]
    for info in lowering.functions:
        if info.entry:
            keys += [
                (id(info.function), name)
                for name, (space, declared) in info.storage.items()
                if space == "entry" and _needs_words(views, declared, limited)
            ]
    return keys


def _is_limited(target, source):
    return target in _TARGETS and str(source).lower() not in _LIMITED_SOURCES


def _has_open_unions(program, target):
    """Whether ``program`` declares a union that ``target`` has no form for."""
    return target not in _UNION_TARGETS and any(
        union_size(struct) and not has_word_storage(struct)
        for struct in iter_structs(program)
        if isinstance(struct, A.StructNode)
    )


def _needs_words(views, buffer, limited):
    if not isinstance(buffer, Buffer) or not isinstance(buffer.element, A.NamedType):
        return False
    try:
        shape = views.shape(buffer.element)
        return (limited and _declared_bytes(shape) > ELEMENT_LIMIT) or _is_open(
            views, shape
        )
    except (_ViewError, ValueError):
        return False


def _is_open(views, shape):
    """Whether ``shape`` holds a union that is no vector of words."""
    if shape.form == "array":
        return _is_open(views, shape.element)
    if shape.form == "union":
        size = views.stride(shape)
        return size != views.alignment(shape) or size not in WORD_STORAGE_SIZES
    return shape.form == "struct" and any(
        _is_open(views, member) for _name, member, _offset in shape.members
    )


def _declared_bytes(shape):
    """The bytes of ``shape`` in an HLSL structure, which has no numbers of 8 bits, without padding."""
    if shape.form == "array":
        return shape.count * _declared_bytes(shape.element)
    if shape.form in ("struct", "union"):
        return sum(_declared_bytes(member) for _name, member, _offset in shape.members)
    if shape.form == "opaque":
        _kind, bits, lanes, columns = shape.opaque
        return max(bits // 8, 4 if bits == 8 else 0) * lanes * max(columns, 1)
    columns = shape.count if shape.form == "matrix" else 1
    return shape.bits // 8 * shape.lanes * columns
