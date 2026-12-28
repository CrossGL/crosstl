"""Pack Slang's ReportHitOptix attributes for a Rust intersection entry point.

SPIR-V uses no hit attribute for the empty tuple, otherwise one
HitAttributeKHR record with the signed or unsigned words in source order.
"""

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.optix_reports import OptixReports, intersection_stages
from ..semantics.rewrite import call


def lower_rust_optix_reports(generator, program):
    for stage in intersection_stages(program):
        entry = getattr(stage, "entry_point", None)
        if isinstance(entry, A.FunctionNode):
            reports = _Reports(generator, program)
            reports.run(entry, stage)
            if reports.layout and reports.explicit_attributes:
                reports.refuse(
                    "cannot combine a packed tuple with another hit attribute record"
                )


class _Reports(OptixReports):
    pack_empty = False
    shadow_error = "ReportHit is shadowed by a declaration"
    arity_error = "expected distance, hit kind and at most eight attribute words"
    type_error = "each attribute must have a known int or uint type"

    def __init__(self, generator, program):
        super().__init__(program)
        self.generator = generator
        self.layout = None
        self.explicit_attributes = False

    def refuse(self, reason):
        self.generator.refuse_lowering(f"ray tracing: ReportHitOptix: {reason}")

    def visit(self, node):
        if (
            getattr(node, "operation", None) == "ReportHit"
            or call_name(node) == "ReportHit"
        ) and len(node.arguments) == 3:
            self.explicit_attributes = True
        super().visit(node)

    def pack(self, report, kinds, arguments):
        if self.layout is None:
            self.layout = kinds
            self.type_name = self.tuple_structure(kinds).name
            self.value_name = self.names.fresh("crossgl_hit_attributes")
            self.program.global_variables.append(
                A.VariableNode(
                    self.value_name,
                    A.NamedType(self.type_name),
                    attributes=[A.AttributeNode("hitAttributeEXT")],
                )
            )
        elif kinds != self.layout:
            return self.refuse(
                "one intersection entry needs a single hit attribute layout"
            )
        # The block runs inside short circuits, loops and conditionals, exactly
        # where the report was reached. Its value is the acceptance boolean.
        write = A.AssignmentNode(
            A.IdentifierNode(self.value_name), call(self.type_name, arguments)
        )
        return A.CommaExpressionNode([write, report])
