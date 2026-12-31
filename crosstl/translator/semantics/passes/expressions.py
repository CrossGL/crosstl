"""Expressions: initializers, math calls, comparisons, swizzles, boolean operations and atomics."""

from __future__ import annotations

from ..aggregate_calls import store_aggregate_calls
from ..aggregate_equality import lower_aggregate_equality
from ..assigned_places import write_after_assignments
from ..assignment_order import mark_assignment_order
from ..assignments_in_order import settle_assignment_order
from ..atomic_fences import lower_atomic_fences
from ..atomic_forms import canonicalize_atomic_calls, hlsl_out_argument_atomics
from ..atomic_operand_types import convert_atomic_operands
from ..atomic_subtraction import lower_atomic_subtraction
from ..bfloat16_math import compute_bfloat16_math
from ..bfloat16_values import lower_bfloat16_values
from ..bool_number_conversions import write_bool_number_conversions
from ..boolean_reductions import lower_boolean_reductions
from ..brace_initializers import type_brace_initializers
from ..buffer_identity import ask_host_about_buffers
from ..comma_statements import split_comma_statements
from ..complex_conversions import convert_registered_structures
from ..composed_functions import lower_composed_functions
from ..conditional_places import write_to_chosen_places
from ..constant_table_arguments import copy_constant_arrays
from ..declaration_scopes import separate_local_names
from ..device_references import lower_device_references
from ..enum_values import lower_enum_values
from ..float_bit_atomics import lower_float_bit_atomics
from ..float_relations import lower_float_relations
from ..generic_deduction import write_generic_arguments
from ..glsl_implicit_conversions import write_glsl_conversions
from ..hlsl_call_forms import rewrite_hlsl_call_forms
from ..hlsl_intrinsic_helpers import lower_hlsl_intrinsics
from ..integer_dots import lower_integer_dots
from ..integer_magnitudes import FUNCTIONS as MAGNITUDES
from ..integer_magnitudes import write_integer_magnitudes
from ..local_references import lower_local_references
from ..match_chains import join_match_arms
from ..match_statements import lower_match_statements
from ..matrix_scalar_operands import convert_matrix_scalar_operands
from ..metal_math_spellings import METAL_MATH_SPELLINGS, lower_metal_math_spellings
from ..narrow_list_values import convert_narrow_list_values
from ..narrow_operands import convert_narrow_operands
from ..non_finite_constants import write_non_finite_constants
from ..non_uniform_indices import strip_non_uniform_qualifiers
from ..numeric_traits import lower_numeric_traits
from ..output_argument_copies import copy_output_arguments
from ..overlapping_references import share_overlapping_references
from ..packed_functions import lower_packed_functions
from ..pointed_locals import name_pointed_locals
from ..portable_math import lower_portable_math
from ..powi_helpers import lower_powi_calls
from ..program_words import ATOMIC_WORDS, MATRIX_TYPE_WORDS
from ..runtime_global_initializers import lower_runtime_global_initializers
from ..scalar_brace_values import zero_empty_scalar_initializers
from ..scalar_swizzles import expand_scalar_swizzles
from ..scalar_vector_stores import repeat_scalar_stores
from ..subpass_inputs import lower_subpass_inputs
from ..tail_values import return_tail_values
from ..texture_swizzles import canonicalize_texture_swizzles
from ..threadgroup_memory import place_threadgroup_memory
from ..union_byte_updates import write_out_union_byte_updates
from ..union_constructors import write_union_constructors
from ..union_lane_words import read_union_lanes
from ..union_wide_members import split_wide_union_members
from ..union_word_views import split_union_word_views
from ..unused_templates import drop_unused_templates
from ..unused_unions import drop_unused_unions
from ..value_checks import check_values
from ..vector_logic import lower_vector_logic
from ..vector_selections import lower_vector_selections
from ..vector_value_conversions import write_vector_conversions
from ..volatile_unions import check_volatile_union_storage
from ..weak_compare_exchange import lower_weak_compare_exchange
from ..workgroup_initializers import settle_workgroup_initializers
from ..wrapped_constants import fold_wrapped_constants
from ..zero_structures import shorten_zero_structures

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    lower_numeric_traits(program, report.target)
    zero_empty_scalar_initializers(program, report.target)
    settle_workgroup_initializers(program, report.source, report.target)
    shorten_zero_structures(program, report.target)
    lower_match_statements(program, report.target)
    join_match_arms(program, report.source)
    drop_unused_templates(program, report.target, source=report.source)
    drop_unused_unions(program, report.target)
    if report.may_use_part("volatile"):
        check_volatile_union_storage(program, report.target)
    write_generic_arguments(program, report.target)
    return_tail_values(program, report.target)
    type_brace_initializers(program, report.source, report.target)
    convert_narrow_list_values(program, report.target)
    check_values(program, report, entry_point, lowering=True)
    if report.may_use(MAGNITUDES):
        write_integer_magnitudes(program, report.target)
    write_glsl_conversions(program, report.source, report.target)
    lower_composed_functions(program, report.target)
    convert_registered_structures(program, report.target)
    lower_bfloat16_values(program, report.target)
    compute_bfloat16_math(program, report.target)
    # The helpers these calls become have declared result types, which the conversions read.
    lower_hlsl_intrinsics(program, report.target, source=report.source)
    write_vector_conversions(program, report.source, report.target)
    convert_narrow_operands(program, report.source, report.target)
    write_non_finite_constants(program, report.target)
    lower_runtime_global_initializers(program, report.target)
    lower_portable_math(program, report.target, source=report.source)
    lower_integer_dots(program, report.target)
    if report.may_use(("f32tof16_",)):
        lower_packed_functions(program, report.target)
    rewrite_hlsl_call_forms(program, report.target)
    # An exported OpenCL call such as native_exp10 can already have become exp10.
    if report.may_use_part(*METAL_MATH_SPELLINGS):
        lower_metal_math_spellings(program, report.target)
    # The pass also diagnoses declarations with the reserved cgl_rule_powi_ prefix.
    if report.may_use_part("powi"):
        lower_powi_calls(program, report.target)
    if report.may_use(("isordered", "isunordered", "isnormal")):
        lower_float_relations(program, report.target)
    if lower_enum_values(program, report.target, source=report.source):
        # An enumeration that is a number now has a number's zero.
        zero_empty_scalar_initializers(program, report.target)
    write_after_assignments(program, report.target)
    if lower_local_references(program, report.target):
        write_to_chosen_places(program, report.target)
    name_pointed_locals(program, report.target)
    share_overlapping_references(program, report.target)
    write_union_constructors(program, report.target)
    split_wide_union_members(program, report.target)
    write_out_union_byte_updates(program, report.target)
    split_union_word_views(program, report.target)
    read_union_lanes(program, report.target)
    lower_device_references(program, report.target)
    place_threadgroup_memory(program, report.target)
    split_comma_statements(program, report.target)
    separate_local_names(program, report.source, report.target)
    canonicalize_texture_swizzles(program)
    expand_scalar_swizzles(program)
    repeat_scalar_stores(program, report.target)
    ask_host_about_buffers(program, report.target)
    store_aggregate_calls(program, report.target)
    compared = lower_aggregate_equality(program, report.target)
    lower_vector_logic(program, report.target)
    lower_vector_selections(program, report.target, report.source)
    # Matrix and aggregate comparisons can introduce reductions of vector comparisons.
    matrices = report.may_use_part(*MATRIX_TYPE_WORDS)
    if compared or matrices or report.may_use(("any", "all")):
        lower_boolean_reductions(program, report.target)
    write_bool_number_conversions(program, report.target)
    fold_wrapped_constants(program, report.target)
    if matrices:
        convert_matrix_scalar_operands(program, report.target)
    lower_subpass_inputs(program, report.target)
    strip_non_uniform_qualifiers(program, report.target)
    if report.may_use_part(*ATOMIC_WORDS):
        lower_float_bit_atomics(program, report.target)
        lower_atomic_subtraction(program, report.target)
        canonicalize_atomic_calls(program, report.target)
        convert_atomic_operands(program, report.target)
        lower_weak_compare_exchange(program, report.target)
    lower_atomic_fences(program, report.target)
    if report.may_use_part(*ATOMIC_WORDS):
        hlsl_out_argument_atomics(program, report.target)
    mark_assignment_order(program, report.source)
    settle_assignment_order(program, report.source, report.target)
    copy_output_arguments(program, report.target)
    copy_constant_arrays(program, report.target)
