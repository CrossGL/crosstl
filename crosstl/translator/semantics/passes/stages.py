"""Stage interfaces: built-in inputs and outputs, attributes, and geometry, tessellation, mesh and ray stages."""

from __future__ import annotations

from ..absent_fragment_inputs import (
    ABSENT_INPUT_WORDS,
    compute_absent_fragment_inputs,
)
from ..addressed_locals import declare_addressed_locals
from ..aliased_buffers import share_aliased_buffers
from ..aliased_references import point_aliased_references
from ..array_starts import pass_whole_arrays
from ..atomic_counters import lower_atomic_counters
from ..barrier_shared_loads import load_shared_values_uniformly
from ..barriers_in_branches import share_barriers_in_branches
from ..blend_sources import place_blend_sources
from ..builtin_definitions import define_builtin_functions
from ..builtin_input_reads import pass_builtin_inputs
from ..builtin_output_writes import (
    convert_signed_builtin_outputs,
    declare_builtin_outputs,
)
from ..builtin_values import canonicalize_builtin_values
from ..byte_address_wide_atomics import lower_byte_address_wide_atomics
from ..chosen_locals import gather_chosen_locals
from ..common_group_memory import share_group_memory
from ..compute_derivatives import DERIVATIVE_WORDS, write_compute_derivatives
from ..compute_entry_resources import (
    hoist_compute_entry_resources,
    separate_compute_entry_resources,
)
from ..compute_entry_values import lower_compute_entry_values
from ..compute_input_parameters import lower_compute_input_parameters
from ..constant_array_arguments import bind_constant_arrays
from ..constant_block_pointers import lower_pointers_and_blocks
from ..derivative_groups import QUAD_OPERATIONS, check_formed_quads
from ..distance_parameters import pass_distance_arrays
from ..dxr_ray_interfaces import lower_dxr_ray_interfaces
from ..empty_stage_structures import drop_empty_stage_structures
from ..fragment_colour_outputs import name_fragment_colour_outputs
from ..fragment_input_structures import separate_fragment_inputs
from ..fragment_positions import widen_fragment_positions
from ..geometry_streams import lower_geometry_streams
from ..glsl_hit_objects import lower_hit_objects, split_hit_object_declarations
from ..glsl_mesh_stages import raise_glsl_mesh_stages
from ..grid_quads import exchange_grid_quads
from ..group_arrays import join_group_arrays
from ..hlsl_geometry_streams import raise_glsl_geometry_streams
from ..hlsl_tess_factors import fit_tess_factors_to_domain
from ..hlsl_triangle_corners import (
    write_hlsl_triangle_corners,
    write_metal_triangle_corners,
)
from ..hlsl_unsigned_system_values import deliver_unsigned_system_values
from ..host_found_functions import drop_host_function_attributes
from ..host_threadgroup_memory import declare_host_threadgroup_memory
from ..inout_sample_masks import separate_inout_sample_masks
from ..inout_stage_parameters import (
    release_unused_colour_structures,
    return_integer_builtin_outputs,
    split_inout_stage_parameters,
)
from ..interface_block_instances import declare_interface_block_instances
from ..invariant_outputs import compute_invariant_outputs_precisely
from ..joined_distances import join_distance_members
from ..linked_varyings import locate_tessellation_varyings
from ..local_case_labels import write_local_case_labels
from ..loose_composite_varyings import gather_composite_varyings
from ..mesh_output_counts import set_counts_in_every_invocation
from ..mesh_output_order import order_mesh_outputs
from ..mesh_output_values import mesh_parts_linked_apart, store_whole_mesh_values
from ..mesh_primitive_inputs import mark_primitive_inputs
from ..metal_clip_distances import carry_clip_distances
from ..metal_dispatch_inputs import lower_metal_dispatch_inputs
from ..metal_lane_functions import lower_metal_lane_functions
from ..metal_ray_dispatch import lower_metal_ray_dispatch
from ..metal_simd_group_width import require_metal_simd_group_width
from ..metal_vector_scalar_operands import convert_metal_vector_scalar_operands
from ..module_stage_outputs import adopt_module_stage_outputs
from ..nested_stage_interfaces import flatten_nested_stage_interfaces
from ..object_pointers import resolve_object_pointers
from ..output_parameter_results import return_output_parameters
from ..packed_components import pack_shared_locations
from ..partitioned_waves import lower_partitioned_wave_operations
from ..per_vertex_inputs import receive_metal_vertex_values
from ..point_sprites import draw_point_sprites
from ..pointer_members import split_pointer_members
from ..pointer_outputs import write_pointer_outputs
from ..post_depth_coverage import settle_post_depth_coverage
from ..private_view_copies import copy_private_views
from ..private_views import lower_private_views
from ..program_words import WAVE_WORDS
from ..quad_inputs import lower_quad_inputs
from ..ray_queries import adapt_ray_queries
from ..resource_shadows import rename_workgroup_shadows
from ..returned_output_structures import return_output_structures
from ..rust_stage_builtins import drop_builtin_declarations
from ..shading_rate_flags import lower_shading_rate_flags
from ..single_mesh_dispatch import join_mesh_dispatches
from ..single_mesh_output_counts import join_mesh_output_counts
from ..slang_linear_centroids import evaluate_linear_inputs
from ..slang_patch_constants import drop_unread_patch_primitive_ids
from ..slang_point_size import drop_fragment_point_sizes
from ..slang_vertex_indices import spell_slang_vertex_indices
from ..stage_interface_structs import gather_stage_interface_variables
from ..stage_varying_links import link_stage_varyings
from ..static_members import drop_static_members
from ..storage_blocks import ARRAY_LENGTH
from ..storage_buffer_objects import (
    BUFFER_COUNTER_WORDS,
    QUEUE_WORDS,
    lower_buffer_objects,
)
from ..struct_constructor_conversions import convert_struct_constructor_arguments
from ..struct_copies import unwrap_struct_copies
from ..struct_scalar_splats import expand_struct_scalar_splats
from ..subgroup_rotations import lower_wave_rotations
from ..task_payload_storage import declare_task_payload_storage
from ..tessellation_patches import lower_tessellation_patches
from ..threadgroup_memory import (
    name_group_memory_apart,
    place_threadgroup_memory,
    share_function_memory,
)
from ..triangle_corners import read_triangle_corners
from ..uneven_loops import even_out_loops
from ..union_lane_words import read_union_lanes
from ..union_word_views import split_unions_after_pointers
from ..unread_control_points import declare_unread_control_points
from ..untyped_buffers import declare_untyped_buffers
from ..vertex_input_positions import attribute_vertex_input_positions
from ..warp import GROUP_SHUFFLE, WARP_INTRINSICS
from ..wave_operation_helpers import lower_missing_wave_operations
from ..webgl_interface_blocks import split_webgl_interface_blocks
from ..wgsl_mesh_stages import lower_wgsl_mesh_stages
from ..wgsl_point_size import drop_unit_point_size
from ..wgsl_ray_queries import lower_ray_queries
from ..wgsl_ray_stages import lower_wgsl_ray_stages
from ..wgsl_read_only_blocks import mark_unwritten_blocks
from ..wide_lane_moves import move_wide_lanes_as_words
from ..wide_wave_reductions import lower_wide_waves
from ..workgroup_pointer_outputs import pass_workgroup_arrays

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    drop_static_members(program, report.target)
    drop_host_function_attributes(program, report.target)
    drop_empty_stage_structures(program, report.target)
    bind_constant_arrays(program, report.target)
    split_webgl_interface_blocks(program, report.target)
    mark_primitive_inputs(program, report.target)
    if report.may_use_part(*ABSENT_INPUT_WORDS):
        compute_absent_fragment_inputs(program, report.target)
    if report.may_use_part("pervertex", "getattributeatvertex"):
        receive_metal_vertex_values(program, report.target)
    apart = link_stage_varyings(program, report.source, report.target)
    gather_composite_varyings(program, report.target)
    pack_shared_locations(program, report.target)
    apart |= mesh_parts_linked_apart(program, report.target)
    flatten_nested_stage_interfaces(program, report.target, apart)
    carry_clip_distances(program, report.source, report.target)
    widen_fragment_positions(program, report.target)
    lower_shading_rate_flags(program, report.target)
    settle_post_depth_coverage(program, report.target)
    separate_inout_sample_masks(program, report.target)
    pass_distance_arrays(program, report.target)
    join_distance_members(program, report.target)
    declare_builtin_outputs(program, report.target)
    spell_slang_vertex_indices(program, report.target)
    evaluate_linear_inputs(program, report.target)
    separate_fragment_inputs(program, report.target)
    return_output_structures(program, report.target)
    require_metal_simd_group_width(program, report.source, report.target)
    lower_quad_inputs(program, report.target)
    lower_metal_dispatch_inputs(program, report.source, report.target)
    lower_compute_input_parameters(program, report.target, report.source)
    if report.may_use_part("derivative_group", *DERIVATIVE_WORDS):
        check_formed_quads(program, report.target)
        if write_compute_derivatives(program, report.target):
            report.add_names(QUAD_OPERATIONS)
        if exchange_grid_quads(program, report.target):
            report.add_names({GROUP_SHUFFLE})
    if report.may_use_part(*WAVE_WORDS):
        lower_metal_lane_functions(program, report.target)
        lower_wide_waves(program, report.target)
        lower_missing_wave_operations(program, report.target)
        if report.target == "wgsl":
            # Their helpers read the lane number, which the next pass hands to a WGSL function as an argument.
            lower_partitioned_wave_operations(program, report.target)
            lower_wave_rotations(program, report.target)
            move_wide_lanes_as_words(program, report.target)
    pass_builtin_inputs(
        program,
        report.target,
        entry_point,
        may_use_warps=report.may_use(WARP_INTRINSICS),
    )
    name_fragment_colour_outputs(program, report.target)
    attribute_vertex_input_positions(program, report.target)
    draw_point_sprites(program, report.target)
    canonicalize_builtin_values(program, report.target)
    split_inout_stage_parameters(program, report.target)
    return_integer_builtin_outputs(program, report.target)
    release_unused_colour_structures(program, report.target)
    deliver_unsigned_system_values(program, report.target)
    declare_unread_control_points(program, report.target)
    lower_compute_entry_values(program, report.target)
    hoist_compute_entry_resources(program, report.target)
    separate_compute_entry_resources(program, report.target)
    if report.source in {"cuda", "hip"} and report.target == "metal":
        # The helper still owns its static arrays here. Replace its pointer
        # outputs before those declarations move to module scope.
        pass_workgroup_arrays(program)
    declare_host_threadgroup_memory(program, report.target, report.source)
    share_function_memory(program, report.target, report.source)
    rename_workgroup_shadows(program, report.target)
    if report.target == "rust":
        place_threadgroup_memory(program, report.target)
    lower_atomic_counters(program, report.target)
    if report.target == "wgsl":
        lower_buffer_objects(program, report.target)
    elif report.target == "rust" and report.may_use(BUFFER_COUNTER_WORDS):
        lower_buffer_objects(program, report.target, queues=report.may_use(QUEUE_WORDS))
    join_group_arrays(program, report.target)
    share_group_memory(program, report.target)
    name_group_memory_apart(program, report.target)
    share_aliased_buffers(
        program,
        report.target,
        report.source,
        may_query_length=report.may_use({ARRAY_LENGTH}),
    )
    lower_byte_address_wide_atomics(program, report.target)
    gather_chosen_locals(program, report.target)
    copy_private_views(program, report.target, report.source)
    lower_private_views(program, report.target, report.source)
    point_aliased_references(program, report.target)
    split_pointer_members(program, report.target, report.source)
    # A function that sets a structure's pointer now gives it back through a parameter.
    write_pointer_outputs(program, report.target)
    pass_whole_arrays(program, report.target)
    lower_pointers_and_blocks(program, report.target, report.source)
    declare_addressed_locals(program, report.target)
    declare_untyped_buffers(program, report.target)
    # Values read from words are unpacked with functions that some targets lack.
    define_builtin_functions(program, report.target, report.source)
    split_unions_after_pointers(program, report.target)
    read_union_lanes(program, report.target, after_pointers=True)
    resolve_object_pointers(program, report.target)
    adopt_module_stage_outputs(program, report.target)
    return_output_parameters(program, report.target)
    convert_signed_builtin_outputs(program, report.target)
    gather_stage_interface_variables(program, report.target)
    if report.may_use_part("invariant"):
        compute_invariant_outputs_precisely(program, report.target)
    drop_unit_point_size(program, report.target)
    drop_fragment_point_sizes(program, report.target)
    drop_unread_patch_primitive_ids(program, report.target)
    write_local_case_labels(program, report.target)
    mark_unwritten_blocks(program, report.target)
    place_blend_sources(program, report.target)
    fit_tess_factors_to_domain(program, report.target)
    unwrap_struct_copies(program)
    expand_struct_scalar_splats(program, report.source, report.target)
    convert_metal_vector_scalar_operands(program, report.source)
    convert_struct_constructor_arguments(program)
    if entry_point is None:
        locate_tessellation_varyings(program, report.target)
    lower_tessellation_patches(program, report.target, entry_point)
    drop_builtin_declarations(program, report.target)
    lower_geometry_streams(program, report.target)
    raise_glsl_geometry_streams(program, report.target)
    order_mesh_outputs(program, report.target, report.source)
    raise_glsl_mesh_stages(program, report.target)
    set_counts_in_every_invocation(program, report.target)
    join_mesh_output_counts(program, report.target)
    join_mesh_dispatches(program, report.target)
    store_whole_mesh_values(program, report.target)
    declare_task_payload_storage(program, report.target)
    lower_wgsl_mesh_stages(program, report.target)
    if report.may_use_part("triangle"):
        write_hlsl_triangle_corners(program, report.target)
    # MaybeReorderThread can require a diagnostic even without a hit object.
    hit_objects = report.may_use_part("hitobject", "maybereorderthread")
    if hit_objects:
        split_hit_object_declarations(program, report.target)
    lower_dxr_ray_interfaces(program, report.target)
    if hit_objects:
        lower_hit_objects(program, report.target)
    if report.may_use_part("triangle"):
        read_triangle_corners(program, report.target)
        write_metal_triangle_corners(program, report.target)
    adapt_ray_queries(program, report.target)
    lower_ray_queries(program, report.target)
    lower_wgsl_ray_stages(program, report.target)
    even_out_loops(program, report.target)
    load_shared_values_uniformly(program, report.target)
    share_barriers_in_branches(program, report.target, align_exits=True)
    lower_metal_ray_dispatch(program, report.target)
    declare_interface_block_instances(program, report.target)
