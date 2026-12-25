"""Structured buffers whose element is larger than Direct3D allows.

``RWStructuredBuffer<Log>`` takes elements of at most 2048 bytes (D3D11_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES), and
DXC's validator rejects a larger one. A ``device Log*`` in Metal has no such limit: PyTorch's kernels report errors
through a structure of 15 KB. HLSL output declares such a buffer as ``uint`` words, as :mod:`.memory_views` writes the
memory that pointers to several types reach, with every member at the byte the source's layout gives it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import program_function_nodes
from .memory_places import Buffer, storage_buffer
from .memory_views import ViewWords, _ViewError, layout_rules, packs_vectors

__all__ = ["ELEMENT_LIMIT", "has_large_elements", "large_buffers"]

ELEMENT_LIMIT = 2048
_TARGETS = frozenset({"directx", "hlsl"})
# These languages have the limit too, or lay their blocks out in passes of their own.
_LIMITED_SOURCES = frozenset({"directx", "hlsl", "slang"})


def has_large_elements(program, target, source) -> bool:
    """Whether ``program`` binds a buffer that HLSL output has to declare as words."""
    if target not in _TARGETS or str(source).lower() in _LIMITED_SOURCES:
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
    return any(_is_large(views, buffer) for buffer in buffers if buffer is not None)


def large_buffers(lowering, source):
    """The memory keys of the buffers of ``lowering`` that are declared as words for their size."""
    if (
        lowering.target not in _TARGETS
        or str(source).lower() in _LIMITED_SOURCES
        or lowering.views.rules == "hlsl"
    ):
        return []
    keys = [
        (None, name)
        for name, declared in lowering.globals.items()
        if _is_large(lowering.views, declared)
    ]
    for info in lowering.functions:
        if info.entry:
            keys += [
                (id(info.function), name)
                for name, (space, declared) in info.storage.items()
                if space == "entry" and _is_large(lowering.views, declared)
            ]
    return keys


def _is_large(views, buffer):
    if not isinstance(buffer, Buffer) or not isinstance(buffer.element, A.NamedType):
        return False
    try:
        return _declared_bytes(views.shape(buffer.element)) > ELEMENT_LIMIT
    except (_ViewError, ValueError):
        return False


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
