"""Pointers into a constant argument of a kernel that also needs its other pointers as words.

PyTorch's pooling kernels point into ``constant PoolingParams<5>& params`` and pass one of these pointers or a null
pointer. ``ConstantBuffer<PoolingParams>`` has no words that such a pointer could index. Later passes give the argument
a block of words (:mod:`.constant_block_bytes`), so where the pointers cannot be written before that,
:func:`lower_pointers_and_blocks` declares the blocks first and writes both at once.
"""

from __future__ import annotations

import copy

from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from .constant_block_bytes import TARGETS, mark_narrow_references
from .constant_reference_layouts import (
    ConstantReferenceLayoutError,
    hoist_constant_reference_layouts,
)
from .memory_pointers import lower_memory_pointers, lowered_program
from .memory_views import layout_rules
from .pointer_addresses import refuse_addresses

__all__ = ["lower_pointers_and_blocks"]


def lower_pointers_and_blocks(program, target, source="") -> None:
    """Lower the pointers of ``program``, with the constant arguments as blocks of words where that is needed."""
    try:
        lower_memory_pointers(program, target, source)
        return
    except PointerReinterpretationError as error:
        if target not in TARGETS or layout_rules(source) != "metal":
            raise
        refusal = error
    work = copy.deepcopy(program)
    mark_narrow_references(work, target, source)
    known = {id(block) for block in work.cbuffers or []}
    try:
        hoist_constant_reference_layouts(work, target)
    except ConstantReferenceLayoutError:
        raise refusal from None
    blocks = {
        block.members[0].name
        for block in work.cbuffers or []
        if id(block) not in known
        and declared_buffer_layout(block.attributes) == "metal"
    }
    lowered = lowered_program(work, target, source, blocks) if blocks else None
    if lowered is None:
        raise refusal
    refuse_addresses(lowered, target, source)
    vars(program).update(vars(lowered))
