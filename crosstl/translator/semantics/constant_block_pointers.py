"""Pointers into a constant argument of a kernel.

PyTorch's pooling kernels point into ``constant PoolingParams<5>& params`` and pass one of these pointers or a null
pointer, and other kernels read all of an argument as numbers, ``total((constant float*)&params, 4)``.
``ConstantBuffer<PoolingParams>`` has no words that such a pointer could index. Later passes give the argument
a block of words (:mod:`.constant_block_bytes`), so where the pointers cannot be written before that,
:func:`lower_pointers_and_blocks` declares the blocks first and writes both at once.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.glsl_block_layout import declared_buffer_layout
from ..codegen.pointer_reinterpret import PointerReinterpretationError
from .addressed_references import addressed_arguments
from .constant_block_bytes import TARGETS as _WORD_TARGETS
from .constant_block_bytes import mark_narrow_references
from .constant_reference_layouts import (
    ConstantReferenceLayoutError,
    hoist_constant_reference_layouts,
)
from .memory_pointers import lower_memory_pointers, lowered_program
from .memory_views import layout_rules
from .pointer_addresses import refuse_addresses

__all__ = ["lower_pointers_and_blocks"]

TARGETS = _WORD_TARGETS | {"directx", "opengl", "rust"}
# These keep a pointer that has no form without a word, and refuse it later.
_LEFT_TO_THE_GENERATOR = frozenset({"rust", "slang", "wgsl"})


def _mark_pointed_arguments(program):
    """Mark the arguments that ``program`` points into with the layout of MSL, which places their words."""
    for parameter in addressed_arguments(program):
        if declared_buffer_layout(parameter.attributes) is None:
            parameter.attributes = [
                *(parameter.attributes or []),
                A.AttributeNode("buffer_layout", [A.IdentifierNode("metal")]),
            ]


def lower_pointers_and_blocks(program, target, source="") -> None:
    """Lower the pointers of ``program``, with the constant arguments as blocks of words where that is needed."""
    refusal = None
    try:
        lower_memory_pointers(program, target, source)
    except PointerReinterpretationError as error:
        refusal = error
    if target not in TARGETS or layout_rules(source) != "metal":
        if refusal is not None:
            raise refusal
        return
    if refusal is None and not (
        target in _LEFT_TO_THE_GENERATOR and addressed_arguments(program)
    ):
        return
    lowered = _with_blocks(program, target, source)
    if lowered is None:
        if refusal is not None:
            raise refusal
        return
    refuse_addresses(lowered, target, source)
    vars(program).update(vars(lowered))


def _with_blocks(program, target, source):
    """A copy of ``program`` with its pointers written as indices and its constant arguments as words, or ``None``."""
    work = copy.deepcopy(program)
    mark_narrow_references(work, target, source)
    _mark_pointed_arguments(work)
    known = {id(block) for block in work.cbuffers or []}
    try:
        hoist_constant_reference_layouts(work, target)
    except ConstantReferenceLayoutError:
        return None
    blocks = {
        block.members[0].name
        for block in work.cbuffers or []
        if id(block) not in known
        and declared_buffer_layout(block.attributes) == "metal"
    }
    return lowered_program(work, target, source, blocks) if blocks else None
