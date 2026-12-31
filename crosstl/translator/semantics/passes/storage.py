"""Storage: buffers, constant blocks and arrays take the layout and the form the target gives them."""

from __future__ import annotations

import copy

from ..agreeing_constant_buffers import release_agreeing_constant_buffers
from ..aligned_structures import align_first_members
from ..array_element_buffers import wrap_array_elements
from ..array_parameters import copy_written_array_parameters
from ..array_result_structures import wrap_array_results
from ..array_values import hoist_array_constructors
from ..block_array_arguments import copy_block_arrays
from ..block_buffers import declare_blocks_as_buffers
from ..block_increments import split_block_increments
from ..block_tails import settle_std140_blocks, split_block_tails
from ..block_words import lay_out_blocks_in_words
from ..bool_storage import legalize_bool_storage
from ..bound_uniform_values import declare_bound_uniform_values
from ..buffer_strides import materialize_buffer_strides
from ..call_argument_order import order_call_arguments
from ..constant_block_bytes import mark_narrow_references, read_constant_block_bytes
from ..constant_buffer_layouts import hoist_constant_buffer_layouts
from ..constant_buffer_values import wrap_constant_buffer_values
from ..constant_reference_buffers import (
    declare_constant_references_as_buffers,
    declare_reference_arrays_as_buffers,
)
from ..constant_reference_layouts import hoist_constant_reference_layouts
from ..default_buffer_layouts import mark_default_buffer_layouts
from ..function_table_calls import refuse_function_table_calls
from ..glsl_buffer_array_parameters import bind_buffer_array_parameters
from ..kept_subscripts import keep_subscripts
from ..member_array_arguments import pass_member_arrays_by_value
from ..member_placements import refuse_unplaced_member_offsets
from ..memory_pointers import has_struct_pointers, index_struct_pointers
from ..memory_views import layout_rules
from ..metal_placed_constructors import write_placed_constructors
from ..metal_shared_records import split_shared_records
from ..narrow_storage import (
    keep_source_bytes,
    legalize_narrow_storage,
    may_keep_source_bytes,
)
from ..narrow_uniforms import read_narrow_uniforms
from ..packed_members import refuse_unplaced_packed_members
from ..padded_layouts import legalize_buffer_layouts
from ..per_vertex_inputs import settle_per_vertex_inputs
from ..placed_block_members import pad_placed_block_members
from ..private_union_alignment import align_private_unions
from ..push_constant_layouts import mark_push_constant_layouts
from ..signed_system_value_members import read_signed_system_value_members
from ..storage_blocks import ARRAY_LENGTH, normalize_spirv_storage_blocks
from ..structured_layouts import StructuredLayoutUnsupportedError
from ..unsized_arrays import legalize_unsized_arrays
from ..webgl_buffer_textures import read_buffers_from_textures
from ..written_stage_inputs import copy_written_stage_inputs

__all__ = ["run"]

from ..wgsl_resource_arrays import lower_buffer_arrays


def _lay_out_buffers(program, source, target):
    """Give every buffer with a declared layout a form of ``target``.

    Targets that store 8- and 16-bit values in 32 bits have no such form for a buffer whose narrow values follow
    other rules than their own, as ``device packed_half3*`` does. A program that has one keeps the source's bytes in
    all its buffers (:mod:`..narrow_storage`).
    """
    if not may_keep_source_bytes(program, source, target):
        _lay_out_structures(program, source, target)
        return
    original = copy.deepcopy(program)
    try:
        _lay_out_structures(program, source, target)
    except StructuredLayoutUnsupportedError as refusal:
        try:
            keep_source_bytes(original, source, target)
            _lay_out_structures(original, source, target)
        except StructuredLayoutUnsupportedError:
            raise refusal from None
        # The translation's report reads what the passes noted from the annotations.
        program.annotations.update(original.annotations)
        original.annotations = program.annotations
        vars(program).update(vars(original))


def _lay_out_structures(program, source, target):
    """Store buffers as words where ``target`` lays their elements out differently.

    A pointer to such an element, as a helper function takes one, points at words then, so the pointers of a program
    that has one become the buffer and the element's index first.
    """
    if not has_struct_pointers(program):
        legalize_buffer_layouts(program, target, source)
        return
    original = copy.deepcopy(program)
    try:
        rewritten, refusal = legalize_buffer_layouts(program, target, source), None
    except StructuredLayoutUnsupportedError as error:
        rewritten, refusal = 0, error
    if refusal is None and not (
        rewritten and has_struct_pointers(original, placed=False)
    ):
        return
    if index_struct_pointers(original, target, source):
        vars(program).update(vars(original))
        legalize_buffer_layouts(program, target, source)
    elif refusal is not None:
        raise refusal


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    release_agreeing_constant_buffers(program, report.target)
    if report.target in {"rust", "opencl"}:
        # Their structures hold the bytes, so that the layout passes below compare those.
        legalize_bool_storage(program, report.source, report.target)
    normalize_spirv_storage_blocks(
        program,
        report.source,
        report.target,
        may_query_length=report.may_use({ARRAY_LENGTH}),
    )
    pad_placed_block_members(program, report.target)
    keep_subscripts(program, report.target)
    # Reading a signed field for a compound store repeats its subscript. Keep any side effects first.
    read_signed_system_value_members(program, report.target)
    lay_out_blocks_in_words(program, report.target)
    wrap_array_elements(program, report.target)
    split_block_increments(program, report.target)
    order_call_arguments(program, report.target)
    copy_block_arrays(program, report.target)
    lower_buffer_arrays(program, report.target)
    settle_std140_blocks(program, report.target)
    split_block_tails(program, report.target)
    declare_blocks_as_buffers(program, report.target)
    declare_bound_uniform_values(program, report.target)
    legalize_unsized_arrays(program, report.target)
    bind_buffer_array_parameters(program, report.target)
    read_buffers_from_textures(program, report.source, report.target)
    declare_reference_arrays_as_buffers(program, report.target)
    legalize_narrow_storage(program, report.source, report.target)
    mark_default_buffer_layouts(program, report.target)
    pass_member_arrays_by_value(program, report.target)
    declare_constant_references_as_buffers(program, report.target)
    _lay_out_buffers(program, report.source, report.target)
    split_shared_records(program, report.target)
    materialize_buffer_strides(program, report.target)
    wrap_constant_buffer_values(program, report.target)
    if layout_rules(report.source) == "cuda":
        read_constant_block_bytes(
            program, report.target, report.source, arguments=False
        )
    read_narrow_uniforms(program, report.target, report.source)
    refuse_unplaced_member_offsets(program, report.target)
    mark_push_constant_layouts(program, report.target)
    hoist_constant_buffer_layouts(program, report.target)
    mark_narrow_references(program, report.target, report.source)
    hoist_constant_reference_layouts(program, report.target)
    read_constant_block_bytes(program, report.target, report.source)
    align_first_members(program, report.target)
    refuse_unplaced_packed_members(program, report.target)
    refuse_function_table_calls(program, report.target)
    hoist_array_constructors(program, report.target)
    wrap_array_results(program, report.target)
    copy_written_array_parameters(program, report.target)
    copy_written_stage_inputs(program, report.target)
    settle_per_vertex_inputs(program, report.target)
    align_private_unions(program, report.target)
    write_placed_constructors(program, report.target)
