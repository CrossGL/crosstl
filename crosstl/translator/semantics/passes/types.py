"""Types and the variables that hold them: matrix orders, sizes, bit-fields and storage variables.

The group before has resolved the type aliases, so no pass here reads one.
"""

from __future__ import annotations

from ..array_element_loops import index_array_element_loops
from ..bit_fields import lower_bit_fields
from ..conditional_places import write_to_chosen_places
from ..flat_arrays import flatten_walked_arrays
from ..integer_matrices import lower_integer_matrices
from ..intersection_results import lower_intersection_results
from ..match_values import lower_match_values
from ..matrix_constructors import build_matrices_by_column
from ..matrix_functions import compute_matrices_by_column
from ..matrix_relations import lower_matrix_relations
from ..memory_dereferences import (
    dereference_vector_pointers,
    index_memory_dereferences,
)
from ..pointer_outputs import write_pointer_outputs
from ..program_constants import gather_program_constants
from ..program_words import MATRIX_TYPE_WORDS, STATIC_ASSERTIONS
from ..returned_pointers import inline_pointer_functions
from ..row_major_constant_members import store_row_major_constant_members_transposed
from ..row_major_members import store_row_major_members_transposed
from ..row_major_struct_members import (
    orient_row_major_buffer_struct_members,
    orient_row_major_struct_members,
)
from ..sizeof_values import fold_sizeof_values
from ..static_assertions import resolve_static_assertions
from ..storage_variables import lower_storage_variables
from ..texel_offsets import legalize_texel_offsets
from ..uniform_variables import lower_uniform_variables
from ..workgroup_uniform_load import lower_workgroup_uniform_loads
from ..written_globals import declare_written_globals

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    gather_program_constants(program, report.target)
    lower_workgroup_uniform_loads(program, report.target)
    orient_row_major_buffer_struct_members(program, report.target)
    store_row_major_members_transposed(program, report.target, report.source)
    store_row_major_constant_members_transposed(program, report.target)
    legalize_texel_offsets(program, report.target)
    fold_sizeof_values(program, report.target, lowers_members=True)
    if report.may_use_part(*MATRIX_TYPE_WORDS):
        compute_matrices_by_column(program, report.target)
        lower_matrix_relations(program, report.target, report.source)
        build_matrices_by_column(program, report.target)
    lower_integer_matrices(program, report.target)
    if inline_pointer_functions(program, report.target):
        write_to_chosen_places(program, report.target)
    write_pointer_outputs(program, report.target)
    flatten_walked_arrays(program, report.target)
    index_array_element_loops(program, report.target)
    if report.may_use(("MatchNode", "MatchArmNode")):
        lower_match_values(program, report.target)
    index_memory_dereferences(program, report.target)
    dereference_vector_pointers(program, report.target)
    lower_bit_fields(program, report.target)
    if report.may_use({"hlsl_sizeof"}):
        fold_sizeof_values(program, report.target)
    lower_intersection_results(program, report.target)
    lower_storage_variables(program, report.target)
    lower_uniform_variables(program, report.target)
    declare_written_globals(program, report.target)
    orient_row_major_struct_members(program, report.target)
    if report.may_use(STATIC_ASSERTIONS):
        resolve_static_assertions(program, report.target)
