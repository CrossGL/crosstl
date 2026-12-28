"""Slang ReportHitOptix calls in a DirectX intersection shader.

DXR requires a struct even for an empty tuple. DXC accepts an empty struct
variable, but rejects the empty constructor and a cast from zero. Padding this
tuple would add an attribute.
"""

from __future__ import annotations

from .. import ast as A
from .hlsl_ray_interfaces import RayInterfaceUnsupportedError
from .optix_reports import OptixReports, intersection_stages
from .rewrite import call

__all__ = ["EMPTY_HIT_ATTRIBUTES", "lower_optix_reports"]

EMPTY_HIT_ATTRIBUTES = "hlsl_empty_hit_attributes"


def lower_optix_reports(program):
    """Pack the supported 32-bit integer attributes in order, at the original call site."""
    if any(intersection_stages(program)):
        _Reports(program).run_program()


class _Reports(OptixReports):
    pack_empty = True
    shadow_error = "the program already declares ReportHit"
    arity_error = "DXR requires distance, hit kind and at most eight 32-bit attributes"
    type_error = "attributes must be scalar 32-bit integers"

    def __init__(self, program):
        super().__init__(program)
        self.empty = None

    def refuse(self, reason):
        raise RayInterfaceUnsupportedError(
            "ray_intersection", "hit-attributes", f"ReportHitOptix: {reason}"
        )

    def pack(self, report, kinds, arguments):
        structure = self.tuple_structure(kinds)
        if kinds:
            attributes = call(structure.name, arguments)
        else:
            if self.empty is None:
                structure.add_annotation(EMPTY_HIT_ATTRIBUTES, True)
                self.empty = self.names.fresh("crossgl_empty_hit")
                self.program.global_variables.append(
                    A.VariableNode(
                        self.empty, A.NamedType(structure.name), qualifiers=["static"]
                    )
                )
            attributes = A.IdentifierNode(self.empty)
        report.arguments.append(attributes)
        return report
