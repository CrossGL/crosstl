"""Storage: buffers, constant blocks and arrays take the layout and the form the target gives them."""

from __future__ import annotations

from ..array_parameters import copy_written_array_parameters
from ..array_values import hoist_array_constructors
from ..block_buffers import declare_blocks_as_buffers
from ..buffer_strides import materialize_buffer_strides
from ..constant_block_bytes import read_constant_block_bytes
from ..constant_buffer_layouts import hoist_constant_buffer_layouts
from ..constant_reference_layouts import hoist_constant_reference_layouts
from ..default_buffer_layouts import mark_default_buffer_layouts
from ..member_placements import refuse_unplaced_member_offsets
from ..narrow_storage import legalize_narrow_storage
from ..packed_members import refuse_unplaced_packed_members
from ..push_constant_layouts import mark_push_constant_layouts
from ..stage_io_arrays import refuse_per_vertex_inputs
from ..storage_blocks import normalize_spirv_storage_blocks
from ..structured_layouts import legalize_structured_layouts
from ..unsized_arrays import legalize_unsized_arrays
from ..written_stage_inputs import copy_written_stage_inputs

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    normalize_spirv_storage_blocks(program, report.source, report.target)
    declare_blocks_as_buffers(program, report.target)
    legalize_unsized_arrays(program, report.target)
    legalize_narrow_storage(program, report.source, report.target)
    mark_default_buffer_layouts(program, report.target)
    legalize_structured_layouts(program, report.target)
    materialize_buffer_strides(program, report.target)
    refuse_unplaced_member_offsets(program, report.target)
    mark_push_constant_layouts(program, report.target)
    hoist_constant_buffer_layouts(program, report.target)
    hoist_constant_reference_layouts(program, report.target)
    read_constant_block_bytes(program, report.target, report.source)
    refuse_unplaced_packed_members(program, report.target)
    hoist_array_constructors(program, report.target)
    copy_written_array_parameters(program, report.target)
    copy_written_stage_inputs(program, report.target)
    refuse_per_vertex_inputs(program, report.target)
