"""Restore the ordinary math operations when porting an OpenCL C export to another target."""

from .. import ast as A
from .declared_functions import declared_function_names
from .hub_types import call_name
from .opencl_intrinsics import APPROXIMATE_MATH, PORTABLE_MATH
from .rewrite import child_slot_list, get_child, iter_subtree_nodes, set_child
from .rule_table import source_families


def lower_exported_opencl_math(program, report):
    """Apply the direct importer's fallback after a separate CrossGL export.

    Only consider programs carrying the source's math rules. A bare call
    to an OpenCL-only spelling in ordinary CrossGL still needs a declaration.
    """
    if (
        report.source != "cgl"
        or report.target == "opencl"
        or not report.declared_families
        or not source_families("opencl") <= report.declared_families
        or not report.may_use(APPROXIMATE_MATH)
    ):
        return
    declared = declared_function_names(program)
    for parent in iter_subtree_nodes(program):
        for field, key in child_slot_list(parent):
            call = get_child(parent, field, key)
            if not isinstance(call, A.FunctionCallNode) or call.generic_suffix_present:
                continue
            name = call_name(call)
            if name in declared or APPROXIMATE_MATH.get(name) != len(call.arguments):
                continue
            if name in PORTABLE_MATH:
                call.function = call.name = A.IdentifierNode(PORTABLE_MATH[name])
            else:
                # native_divide and half_divide evaluate both operands once.
                left, right = call.arguments
                division = A.BinaryOpNode(
                    left, "/", right, source_location=call.source_location
                )
                set_child(parent, field, key, division)
