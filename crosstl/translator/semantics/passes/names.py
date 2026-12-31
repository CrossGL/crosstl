"""Names and declarations: every name a program uses is declared, once, where every target can read it.

The passes here run first. Later ones may assume that a structure is declared at module scope, that a method is a
free function, and that each type, function and identifier a body names exists.
"""

from __future__ import annotations

from ...codegen.spirv_inline_requirements import INLINE_REQUIREMENT_ATTRIBUTES
from ...standard_constants import STANDARD_MATH_CONSTANTS
from ...workgroup_operations import WORKGROUP_COLLECTIVES
from .. import declared_types
from ..argument_buffer_addresses import write_argument_buffer_addresses
from ..array_pointer_parameters import point_array_parameters
from ..atomic_counter_buffers import lower_atomic_counters
from ..atomic_subtraction import add_negated_floats
from ..bit_reinterpretations import lower_bit_reinterpretations
from ..block_matrix_orders import distribute_block_matrix_orders
from ..block_parameters import specialize_block_parameters
from ..buffer_array_arguments import pass_buffer_array_indices
from ..buffer_array_pointers import index_buffer_array_pointers
from ..component_addresses import write_component_subscripts
from ..conditional_places import write_to_chosen_places
from ..constant_buffers import pass_constant_buffers_as_values
from ..cooperative_vectors import lower_cooperative_vectors
from ..cube_images import lower_cube_images
from ..debug_printf import write_debug_printf_values
from ..declared_functions import refuse_undeclared_functions
from ..declared_identifiers import record_undeclared_identifiers
from ..declared_types import refuse_undeclared_types, shared_dead_functions
from ..descriptor_heaps import DESCRIPTOR_HEAPS, lower_descriptor_heaps
from ..device_pointers import write_pointers_as_references
from ..device_traps import refuse_device_traps
from ..double_atomics import exchange_doubles
from ..empty_constructors import fill_empty_constructors
from ..endless_generic_structs import refuse_endless_generic_structs
from ..entry_named_structs import rename_entry_named_structs
from ..external_functions import resolve_external_functions
from ..function_shadows import rename_function_shadows
from ..generic_struct_defaults import fill_generic_struct_defaults
from ..host_functions import drop_host_functions
from ..host_pointer_structures import bind_host_pointers
from ..image_atomic_formats import state_atomic_image_formats
from ..inferred_locals import type_inferred_locals
from ..lane_bit_casts import lower_lane_bit_casts
from ..lane_matrices import lower_lane_matrices
from ..launch_sized_memory import pass_launch_sized_memory
from ..leading_type_arguments import name_leading_type_arguments
from ..library_type_names import rename_library_type_names
from ..local_constants import keep_local_constants
from ..local_structs import hoist_local_structs
from ..local_template_constants import write_local_constants_in_generic_arguments
from ..math_constants import lower_double_math_constants
from ..matrix_array_lists import assign_matrix_lists
from ..matrix_row_arguments import pass_matrices_of_rows
from ..metal_half_unpacks import METAL_HALF_UNPACKS, lower_metal_half_unpacks
from ..module_requirements import (
    EXECUTION_MODES,
    drop_module_requirements,
    refuse_execution_modes,
)
from ..narrow_float_atomics import add_narrow_floats_in_words
from ..null_resources import lower_null_resource_tests
from ..one_dimensional_textures import widen_one_dimensional_arrays
from ..overload_conversions import convert_overloaded_arguments
from ..overloaded_functions import (
    rename_array_overloads,
    rename_enum_overloads,
    rename_image_overloads,
    rename_overloaded_functions,
    rename_pointer_overloads,
    rename_reference_overloads,
)
from ..pointer_places import point_into_arrays
from ..portable_opencl_math import lower_exported_opencl_math
from ..program_words import MATRIX_TYPE_WORDS, STATIC_ASSERTIONS
from ..raw_buffer_access import write_raw_buffer_access_as_references
from ..rectangle_textures import lower_rectangle_textures
from ..reference_call_order import evaluate_writes_before_references
from ..render_target_samples import (
    RENDER_TARGET_SAMPLE_CALLS,
    lower_render_target_samples,
)
from ..resource_shadows import (
    rename_constant_shadows,
    rename_image_parameters,
    rename_reference_shadows,
    rename_resource_shadows,
)
from ..resource_values import pass_resources_beside_values
from ..resource_variables import name_resource_variables
from ..resources_of_entries import tie_resources_to_entries
from ..shared_atomic_types import (
    ATOMIC_TYPE_WORDS,
    write_atomic_types_as_scalars,
)
from ..shared_pointer_offsets import select_shared_elements
from ..sized_type_names import respell_sized_types
from ..stage_bound_functions import bind_stage_functions
from ..stage_constant_blocks import hoist_stage_constant_blocks
from ..stepped_writes import split_stepped_writes
from ..stored_values import write_stored_values_as_assignments
from ..struct_declarations import refuse_conflicting_structs
from ..struct_methods import lower_struct_methods
from ..subgroup_matrices import (
    SUBGROUP_MATRIX_NODES,
    follow_matrix_pointers,
    lower_subgroup_matrices,
)
from ..subroutines import lower_subroutines
from ..switch_scopes import declare_switch_locals_first
from ..table_arguments import pass_tables_by_value
from ..template_assertions import resolve_template_assertions
from ..tessellation_factors import write_tessellation_factor_functions
from ..texel_storage_buffers import write_texel_buffers_as_storage
from ..text_literals import write_character_literals, write_text_arguments
from ..texture_buffers import read_texture_buffers
from ..tuple_fields import refuse_tuple_fields
from ..typed_template_calls import instantiate_typed_calls
from ..unread_pointer_members import keep_places_of_unread_pointers
from ..unsized_parameters import resolve_unsized_parameters
from ..untyped_declarations import type_untyped_declarations
from ..void_casts import lower_void_casts
from ..void_returns import split_void_returns
from ..void_values import refuse_void_values
from ..warp import WARP_INTRINSICS, refuse_returning_cuda_warp_helpers
from ..wide_image_atomics import refuse_wide_image_operations
from ..work_graph_nodes import (
    WORK_GRAPH_NAMES,
    check_work_graph_nodes,
    refuse_work_graph_nodes,
)
from ..workgroup_collectives import lower_workgroup_collectives
from ..wrapping_counters import lower_wrapping_counters

__all__ = ["run"]


def _refuse_kernel_libraries(program, report, entry_point) -> None:
    """Refuse a whole file of kernels for GLSL before the other passes; its generator refuses it too, but at the end."""
    if (
        report.target != "opengl"
        or entry_point
        or report.source not in {"cuda", "hip", "opencl"}
    ):
        return
    from ...codegen.glsl_stage_entries import (
        GLSL_STAGE_ENTRY_TYPES,
        refuse_repeated_stage_entries,
    )

    refuse_repeated_stage_entries(program, None, GLSL_STAGE_ENTRY_TYPES)


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    # This refusal does not depend on what a pass writes, so it comes before the time that the passes take.
    if report.may_use(("__trap",)):
        refuse_device_traps(program, report, entry_point)
    drop_host_functions(program, report.target)
    lower_exported_opencl_math(program, report)
    if report.may_use(INLINE_REQUIREMENT_ATTRIBUTES):
        drop_module_requirements(program, report.target)
    if report.may_use(EXECUTION_MODES):
        refuse_execution_modes(program, report.target)
    if report.may_use(("char",)):
        write_character_literals(program, report.target)
    if report.may_use(("string",)):
        write_text_arguments(program, report.target)
    respell_sized_types(program, report.target)
    # The passes below may rename a local constant, but not where a generic argument names it.
    write_local_constants_in_generic_arguments(program, report.target)
    if report.may_use({"TextureBuffer"}):
        read_texture_buffers(program, report.target)
    if report.may_use({"ConstantBuffer", "TextureBuffer"}):
        pass_constant_buffers_as_values(program, report.target)
    if report.may_use(WARP_INTRINSICS):
        refuse_returning_cuda_warp_helpers(program, report.target, entry_point)
    if report.may_use(METAL_HALF_UNPACKS):
        lower_metal_half_unpacks(program, report.target)
    if report.may_use(RENDER_TARGET_SAMPLE_CALLS):
        lower_render_target_samples(program, report.target)
    if report.may_use(("SwitchNode", "ArrayType")):
        keep_local_constants(program)
    hoist_local_structs(program, report.target)
    if report.may_use(("SwitchNode",)):
        declare_switch_locals_first(program)
    refuse_conflicting_structs(program, report.target)
    rename_entry_named_structs(program, report.target)
    rename_library_type_names(program, report.target)
    fill_generic_struct_defaults(program, report.target)
    refuse_endless_generic_structs(program)
    if report.may_use(WORKGROUP_COLLECTIVES):
        lower_workgroup_collectives(program, report.target)
    lower_subroutines(program, report.target)
    bind_stage_functions(program)
    tie_resources_to_entries(program, report.target)
    if report.may_use_part("coopvec"):
        lower_cooperative_vectors(program, report.target)
    state_atomic_image_formats(program, report.target)
    refuse_wide_image_operations(program, report.target)
    write_texel_buffers_as_storage(program, report.target)
    write_tessellation_factor_functions(program, report.target)
    lower_struct_methods(program, report.target)
    rename_pointer_overloads(program, report.target, report.source)
    rename_array_overloads(program, report.target, report.source)
    if report.may_use_part("image", "rwtexture", "rasterizerorderedtexture"):
        rename_image_overloads(program, report.target, report.source)
    pass_resources_beside_values(program, report.target)
    if report.may_use({"buffer_store"}):
        write_stored_values_as_assignments(program)
    name_resource_variables(program, report.target)
    write_to_chosen_places(program, report.target)
    evaluate_writes_before_references(program, report.target, report.source)
    lower_null_resource_tests(program, report.target)
    if write_argument_buffer_addresses(program, report.target, report.source):
        report.add_names(DESCRIPTOR_HEAPS)
    lower_descriptor_heaps(
        program,
        report.target,
        report.source,
        may_use_heaps=report.may_use(DESCRIPTOR_HEAPS),
    )
    # CUDA and HIP rebuild the statement lists. Other targets only
    # need this pass for arrays with a shared memory qualifier.
    if report.target in {"cuda", "hip"} or report.may_use_part("shared", "workgroup"):
        pass_launch_sized_memory(program, report.target)
    # Copying a host structure would otherwise make the binding pass load every
    # pointer, even one the kernel never reads.
    unread = keep_places_of_unread_pointers(program, report.target)
    bind_host_pointers(program, report.target, unread)
    write_component_subscripts(program, report.target)
    point_array_parameters(program, report.target)
    select_shared_elements(program, report.target)
    point_into_arrays(program)
    split_stepped_writes(program, report.target)
    if report.may_use_part("atomicsub"):
        add_negated_floats(program, report.target)
    if report.may_use_part("atomic"):
        exchange_doubles(program, report.target)
    index_buffer_array_pointers(program, report.target)
    pass_buffer_array_indices(program, report.target)
    if report.may_use_part("atomicadd"):
        add_narrow_floats_in_words(program, report.target)
    write_pointers_as_references(program, report.target, report.source)
    write_raw_buffer_access_as_references(program, report.target)
    assign_matrix_lists(program)
    if report.may_use(SUBGROUP_MATRIX_NODES):
        follow_matrix_pointers(program, report.target)
    lower_lane_matrices(program, report.target)
    if report.may_use(SUBGROUP_MATRIX_NODES):
        lower_subgroup_matrices(program, report.target)
    specialize_block_parameters(program, report.target)
    if report.may_use(ATOMIC_TYPE_WORDS):
        write_atomic_types_as_scalars(program, report.target)
    lower_atomic_counters(program, report.target)
    lower_wrapping_counters(program, report.target)
    lower_rectangle_textures(program, report.target)
    lower_cube_images(program, report.target)
    widen_one_dimensional_arrays(program, report.target)
    rename_resource_shadows(program, report.target)
    rename_constant_shadows(program, report.target)
    rename_image_parameters(program, report.target)
    rename_reference_shadows(program, report.target)
    rename_function_shadows(program, report.target)
    split_void_returns(program, report.target)
    hoist_stage_constant_blocks(program, report.target)
    distribute_block_matrix_orders(program, report.target)
    if report.may_use(STATIC_ASSERTIONS):
        resolve_template_assertions(program, report.target)
    if report.may_use(WORK_GRAPH_NAMES):
        refuse_work_graph_nodes(program, report.target)
        check_work_graph_nodes(program, report.target)
    name_leading_type_arguments(program)
    lower_bit_reinterpretations(program, report.target, report.source)
    lower_lane_bit_casts(program, report.target)
    if report.may_use({"printf", "opencl_printf"}) and write_debug_printf_values(
        program, report.source, report.target
    ):
        report.add_names({"printf"})
    # These passes do not change what is reachable in the program, so they share one computation of its unreachable functions.
    with shared_dead_functions():
        with declared_types.shared_child_lists():
            refuse_undeclared_types(program, report.target, entry_point)
            record_undeclared_identifiers(program, report.target, entry_point)
            refuse_undeclared_functions(program, report.target, entry_point)
        _refuse_kernel_libraries(program, report, entry_point)
        resolve_external_functions(program, report.target, entry_point)
    if report.may_use(STANDARD_MATH_CONSTANTS):
        lower_double_math_constants(program, report.target)
    type_untyped_declarations(program, report.target)
    type_inferred_locals(program, report.target)
    instantiate_typed_calls(
        program,
        report.source,
        report.target,
        uses_types=report.may_use_part("half", "f16", "float16", "double", "f64"),
    )
    fill_empty_constructors(program, report.target)
    pass_tables_by_value(program, report.target)
    resolve_unsized_parameters(program, report.target)
    if report.may_use_part(*MATRIX_TYPE_WORDS):
        pass_matrices_of_rows(program, report.target)
    rename_enum_overloads(program, report.target)
    if report.source == "slang":
        # The pass below chooses as C++ does, which slangc does not.
        convert_overloaded_arguments(program, report.target, report.source)
    rename_overloaded_functions(program, report.target, report.source)
    rename_reference_overloads(program, report.target, report.source)
    lower_void_casts(program, report.target)
    refuse_void_values(program, report.target)
    refuse_tuple_fields(program, report.target)
