"""Compile-time values: calls, bindings and extents become numbers, and colliding names are renamed.

Type aliases are resolved here too, so the passes after :func:`~..type_aliases.resolve_type_aliases` never read one.
"""

from __future__ import annotations

from ..binding_constants import fold_binding_constants
from ..builtin_definitions import define_builtin_functions
from ..c_library_arguments import FUNCTIONS as C_LIBRARY_FUNCTIONS
from ..c_library_arguments import promote_c_library_arguments
from ..compile_time_calls import fold_compile_time_calls
from ..computed_constants import set_computed_constants
from ..constant_calls import fold_constant_calls
from ..constant_extents import fold_constant_extents, fold_stage_layout_counts
from ..constant_memory import keep_host_bindings
from ..constant_operations import lower_constant_operations
from ..constructor_field_order import keep_written_field_order
from ..device_private_globals import lower_device_private_globals
from ..fixed_width_math import lower_fixed_width_math
from ..function_name_collisions import rename_colliding_functions
from ..host_constant_types import lower_host_constant_types
from ..host_constants import lower_host_constants, lower_uniform_initializers
from ..integer_dot_products import lower_integer_dot_products
from ..integer_math import lower_integer_math
from ..intrinsic_named_functions import resolve_intrinsic_named_functions
from ..lane_bit_casts import lower_lane_bit_casts
from ..local_extents import fold_local_extents
from ..metal_math_spellings import SQUARED_LENGTHS, write_squared_lengths
from ..predefined_constants import PREDEFINED_CONSTANT_NAMES, lower_predefined_constants
from ..runtime_global_initializers import assign_builtin_global_values
from ..stage_constants import (
    hoist_stage_specialization_constants,
    rename_shared_stage_names,
)
from ..stage_private_variables import (
    assign_global_values_in_entry_points,
    assign_stage_values_in_entry_points,
    hoist_stage_private_variables,
)
from ..static_locals import hoist_static_locals
from ..type_aliases import resolve_type_aliases
from ..vulkan_slots import bind_vulkan_slots

__all__ = ["run"]


def run(program, report, entry_point=None) -> None:
    """Run this group's passes on ``program``, in order."""
    keep_host_bindings(program, report.source, report.target)
    lower_constant_operations(program, report.target)
    # WGSL may acquire a non-finite constant from a quotient above, even when the input named none.
    if report.target == "wgsl" or report.may_use(PREDEFINED_CONSTANT_NAMES):
        lower_predefined_constants(program, report.target)
    hoist_stage_specialization_constants(program, report.target)
    rename_shared_stage_names(program, report.target)
    fold_constant_calls(program, report.target)
    fold_binding_constants(program, report.target)
    bind_vulkan_slots(program, report.target)
    lower_host_constant_types(program, report.target)
    lower_host_constants(program, report.target)
    lower_uniform_initializers(program, report.target)
    fold_constant_extents(program, report.target)
    fold_local_extents(program, report.target)
    fold_compile_time_calls(program, report.target)
    fold_stage_layout_counts(program, report.target)
    resolve_intrinsic_named_functions(program)
    rename_colliding_functions(program)
    # The definitions of library functions depend on the types of their operands.
    # Earlier passes may move an alias, but do not introduce any.
    if report.may_use(("typedef",)) and resolve_type_aliases(program, report.target):
        # The sizes of operands with a named type are known now.
        lower_lane_bit_casts(program, report.target)
    keep_written_field_order(program, report.target)
    if report.may_use(SQUARED_LENGTHS):
        write_squared_lengths(program, report.target)
    lower_integer_dot_products(program, report.target)
    if report.may_use(C_LIBRARY_FUNCTIONS):
        promote_c_library_arguments(program, report.source)
    define_builtin_functions(program, report.target, report.source)
    lower_integer_math(program, report.target)
    lower_fixed_width_math(program, report.target)
    hoist_stage_private_variables(program, report.target)
    if report.may_use_part("gl_"):
        assign_builtin_global_values(program)
    assign_stage_values_in_entry_points(program, report.target)
    set_computed_constants(program, report.target)
    assign_global_values_in_entry_points(program, report.target)
    if report.may_use_part("static"):
        hoist_static_locals(program, report.target)
    lower_device_private_globals(program, report.target)
