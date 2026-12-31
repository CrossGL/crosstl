"""Arithmetic: warp and wave operations, 16-bit and 8-bit types, and the source language's operation rules.

The source's rules are annotated and lowered after the narrow types are legalized. Binary64 math comes after the rule
intrinsics, the rules a target meets for the whole program after it, and the arrays of arrays that WebGL passes between
stages with one length or holds in structures come when no pass adds another. The locals of the functions that passes
added get names apart from the resources' last.
"""

from __future__ import annotations

from ..annotate import Annotator
from ..atomic_volatile_memory import drop_atomic_volatile, drop_value_volatile
from ..atomics_ahead import run_atomics_ahead
from ..barriers_in_branches import share_barriers_in_branches
from ..bfloat16 import legalize_bfloat16
from ..bit_functions import legalize_bit_functions
from ..block_matrix_orders import drop_orders_without_memory
from ..bool_storage import legalize_bool_storage
from ..builtin_definitions import define_builtin_functions
from ..compound_conversions import write_compound_conversions
from ..converted_reference_arguments import convert_reference_arguments
from ..double_literals import round_suffixed_double_literals, type_double_literals
from ..double_narrowing import narrow_double_arithmetic
from ..glsl_es_stage_arrays import flatten_stage_arrays
from ..half import legalize_half_floats
from ..half_matrix_rounding import round_half_matrices
from ..libm_binary64 import lower_binary64_math
from ..literal_arguments import type_literal_arguments
from ..logical_wave_operations import write_logical_wave_operations
from ..lower import Lowerer
from ..metal_double_calls import drop_unused_double_overloads
from ..metal_double_copies import copy_double_words
from ..metal_integer_reciprocals import preserve_integer_reciprocals
from ..mixed_operands import widen_mixed_operands
from ..narrow import legalize_narrow_integers
from ..narrow_arithmetic import wrap_narrow_arithmetic
from ..overload_arguments import convert_overload_arguments
from ..overload_conversions import convert_overloaded_arguments
from ..overloaded_functions import rename_small_overloads, rename_wide_overloads
from ..partitioned_waves import lower_partitioned_wave_operations
from ..program_families import discharge_program_families
from ..program_words import MATRIX_TYPE_WORDS, WAVE_WORDS
from ..resource_shadows import rename_resource_shadows
from ..rule_table import source_families
from ..sign_results import write_sign_results
from ..slang_wide_comparisons import compare_wide_constants
from ..small_float_conversions import write_small_float_conversions
from ..software_doubles import compute_doubles_in_integers
from ..spirv_instructions import refuse_spirv_instructions
from ..subgroup_rotations import lower_wave_rotations
from ..threadgroup_memory import place_threadgroup_memory
from ..transposed_products import multiply_before_transposing
from ..unroll_sizes import limit_unrolling
from ..unsigned_promotion import promote_unsigned_operands
from ..unwritten_references import pass_unwritten_references_by_value
from ..warp import WARP_INTRINSICS, legalize_cuda_warp_intrinsics
from ..warp_barrier_checks import check_warp_barriers
from ..webgl_bit_functions import lower_webgl_bit_functions
from ..webgl_nested_arrays import wrap_nested_arrays
from ..wide_integers import legalize_wide_integers
from ..wide_lane_moves import move_wide_lanes_as_words
from ..wide_switches import lower_wide_switches

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    convert_reference_arguments(program, report.target)
    if report.may_use(WARP_INTRINSICS):
        legalize_cuda_warp_intrinsics(program, report.target, entry_point)
        share_barriers_in_branches(
            program, report.target, everywhere=True, align_exits=True
        )
        check_warp_barriers(program, report.target, entry_point)
        if report.target == "rust":
            # The emulation's arrays are workgroup memory, which rust-gpu takes as arguments of the entry point.
            place_threadgroup_memory(program, report.target)
    if report.may_use_part(*WAVE_WORDS):
        lower_partitioned_wave_operations(program, report.target)
        lower_wave_rotations(program, report.target)
        write_logical_wave_operations(program, report.target)
        # These helpers read other lanes' values, including 64-bit values.
        move_wide_lanes_as_words(program, report.target)
    widen_mixed_operands(program)
    write_compound_conversions(program, report.source, report.target)
    promote_unsigned_operands(program, report.source, report.target)
    narrow_double_arithmetic(program, report.target)
    if report.target != "metal" and report.may_use_part("half", "f16", "float16"):
        write_small_float_conversions(program, report.target)
    convert_overloaded_arguments(program, report.target, report.source)
    convert_overload_arguments(program, report.target)
    copies_doubles = (
        report.target == "metal"
        and report.source in {"cuda", "hip"}
        and report.may_use_part("double", "f64")
    )
    if copies_doubles:
        # An overload that nothing calls does not keep the others from being told apart.
        drop_unused_double_overloads(program)
    rename_small_overloads(program, report.target, report.source)
    legalize_bfloat16(program, report.source, report.target)
    legalize_half_floats(program, report.source, report.target)
    if report.may_use_part(*MATRIX_TYPE_WORDS):
        round_half_matrices(program, report.target)
    legalize_bit_functions(program, report.source, report.target)
    legalize_narrow_integers(program, report.source, report.target)
    wrap_narrow_arithmetic(program, report.source, report.target)
    if report.may_use_part("spirv"):
        refuse_spirv_instructions(program, report.target)
    Annotator(program, report.source, report, report.declared_families).run()
    lowerer = Lowerer(program, report.target, report)
    lowerer.run()
    if report.may_use_part("_rte"):
        # A conversion that rounds to even calls a function that some targets lack.
        define_builtin_functions(program, report.target, report.source)
    families = source_families(report.source) | report.declared_families
    if lowerer.needs_binary64_math:
        rewritten = lower_binary64_math(
            program, report.target, report.source, families=families
        )
        if rewritten and report.target == "opencl":
            # The new range-reduction helpers use packDouble2x32 and unpackDouble2x32.
            define_builtin_functions(program, report.target, report.source)
    discharge_program_families(program, families, report)
    rename_wide_overloads(program, report.target)
    type_literal_arguments(program, report.source, report.target)
    if report.may_use(("sign",)):
        write_sign_results(program, report.target)
    lower_wide_switches(program, report.target)
    if report.may_use_part("double", "f64", "dvec", "dmat"):
        if copies_doubles:
            copy_double_words(program, report.source)
        compute_doubles_in_integers(program, report.target, report.source)
    legalize_wide_integers(program, report.target)
    lower_webgl_bit_functions(program, report.target)
    legalize_bool_storage(program, report.source, report.target)
    round_suffixed_double_literals(program, report.target)
    if report.target == "slang":
        type_double_literals(program)
        compare_wide_constants(program)
    flatten_stage_arrays(program, report.target)
    wrap_nested_arrays(program, report.target)
    if report.may_use_part("volatile"):
        drop_atomic_volatile(program, report.target)
        drop_value_volatile(program, report.target, report.source)
    if report.may_use_part("atomic"):
        run_atomics_ahead(program, report.target)
    if report.may_use_part(*MATRIX_TYPE_WORDS):
        multiply_before_transposing(program, report.target)
        drop_orders_without_memory(program, report.target)
    if report.may_use(("unroll",)):
        limit_unrolling(program, report.source, report.target)
    # The functions that passes add have parameters and locals too.
    rename_resource_shadows(program, report.target)
    pass_unwritten_references_by_value(program, report.target)
    preserve_integer_reciprocals(program, report)
