"""Built-in values and constructs a program may not use as written, before their bodies are rewritten."""

from __future__ import annotations

from ..adaptive_literals import type_adaptive_literals
from ..argument_conditions import drop_argument_conditions
from ..buffer_references import legalize_buffer_references
from ..builtin_names import resolve_builtin_names
from ..builtin_stage_functions import refuse_misplaced_builtin_functions
from ..builtin_stage_identifiers import refuse_misplaced_builtin_identifiers
from ..builtin_stages import refuse_misplaced_builtins
from ..compiler_hints import drop_compiler_hints
from ..compute_input_parameters import bind_compute_input_aliases
from ..declared_builtin_inputs import read_builtin_inputs_by_name
from ..device_variables import refuse_device_variables
from ..direct3d_draw_bases import add_direct3d_draw_bases
from ..double_constants import write_double_constants
from ..group_memory_limits import drop_group_memory_limits
from ..hit_objects import declare_hit_objects_locally, refuse_hit_objects
from ..interpolation_qualifiers import canonicalize_interpolation_qualifiers
from ..matrix_spellings import MATRIX_WORDS, refuse_ambiguous_matrix_spellings
from ..metal_argument_buffers import legalize_metal_resource_types
from ..optional_outputs import settle_optional_outputs
from ..reference_members import point_reference_members
from ..relative_vertex_ids import lower_relative_vertex_ids
from ..required_wave_sizes import lower_required_wave_sizes
from ..shader_execution_reordering import (
    REORDER_THREAD_CALLS,
    refuse_shader_execution_reordering,
)
from ..spirv_instance_ids import lower_spirv_instance_ids

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    drop_compiler_hints(program, report.target)
    drop_argument_conditions(program, report.target)
    legalize_buffer_references(program, report.target)
    resolve_builtin_names(program, report.target)
    settle_optional_outputs(program, report.target)
    canonicalize_interpolation_qualifiers(program, report.target)
    type_adaptive_literals(program, report.source)
    if report.may_use_part("double", "f64", "dvec", "dmat"):
        write_double_constants(program, report.source, report.target)
    refuse_misplaced_builtins(program, report.target)
    read_builtin_inputs_by_name(program, report.target)
    if report.may_use_part("input"):
        bind_compute_input_aliases(program, report.target)
    # Both checks read the same bodies. Keep their call and identifier lists local to this pass.
    uses = {}
    refuse_misplaced_builtin_identifiers(program, report.target, _uses=uses)
    refuse_misplaced_builtin_functions(program, report.target, _uses=uses)
    add_direct3d_draw_bases(program, report.target)
    lower_relative_vertex_ids(program, report.target)
    lower_spirv_instance_ids(program, report.target)
    if report.may_use_part(*MATRIX_WORDS):
        refuse_ambiguous_matrix_spellings(program, report.target)
    if report.may_use_part("hitobject"):
        refuse_hit_objects(program, report.target)
        declare_hit_objects_locally(program, report.target)
    if report.may_use(REORDER_THREAD_CALLS):
        refuse_shader_execution_reordering(program, report.target)
    lower_required_wave_sizes(program, report.target)
    drop_group_memory_limits(program)
    point_reference_members(program, report.target)
    legalize_metal_resource_types(program, report.target, words=report.words)
    refuse_device_variables(program, report.target)
