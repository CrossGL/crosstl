"""Slang ReportHitOptix calls in a DirectX intersection shader.

Slang v2026.20 hlsl.meta.slang:21237-46 specifies the non-CUDA target as
ReportHit(tHit, hitKind, makeTuple(expand each attribs)). DXR requires a struct even
for an empty tuple. DXC accepts an empty struct variable, but rejects the empty
constructor and a cast from zero. Padding this tuple would add an attribute.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import FreshNames
from .hlsl_ray_interfaces import RayInterfaceUnsupportedError
from .hub_types import INT32, UINT32, call_name
from .rewrite import (
    call,
    child_slot_list,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["EMPTY_HIT_ATTRIBUTES", "lower_optix_reports"]

EMPTY_HIT_ATTRIBUTES = "hlsl_empty_hit_attributes"


def lower_optix_reports(program):
    """Pack the supported 32-bit integer attributes in order, at the original call site."""
    if any(
        getattr(s, "stage", None) == A.ShaderStage.RAY_INTERSECTION
        for s in program_stages(program)
    ):
        _Reports(program).run_program()


def _refuse(reason):
    raise RayInterfaceUnsupportedError(
        "ray_intersection", "hit-attributes", f"ReportHitOptix: {reason}"
    )


class _Reports(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.names = None
        self.types = {}
        self.empty = None

    def declared(self, name):
        return (
            name in self.scope.functions
            or name in self.scope.structs
            or self.scope.is_declared(name)
        )

    def repeatable(self, argument):
        return is_pure(argument) and not any(
            isinstance(expr, A.FunctionCallNode)
            and call_name(expr) in self.scope.functions
            for expr in iter_subtree_nodes(argument)
        )

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if (
                not isinstance(child, A.FunctionCallNode)
                or call_name(child) != "ReportHitOptix"
            ):
                continue
            if self.declared("ReportHitOptix"):
                continue
            if self.declared("ReportHit"):
                _refuse("the program already declares ReportHit")
            arguments = child.arguments
            if not 2 <= len(arguments) <= 10:
                _refuse(
                    "DXR requires distance, hit kind and at most eight 32-bit attributes"
                )
            if any(not self.repeatable(arg) for arg in arguments):
                _refuse(
                    "packing arguments with side effects could change their evaluation order"
                )
            attributes = self.pack(arguments[2:])
            report = A.RayTracingOpNode(
                "ReportHit",
                [*arguments[:2], attributes],
                source_location=child.source_location,
            )
            set_child(node, field, key, report)

    visit_declaration = visit

    def pack(self, arguments):
        kinds = tuple(self.scope.infer_certain(arg) for arg in arguments)
        if any(kind not in (UINT32, INT32) for kind in kinds):
            _refuse("attributes must be scalar 32-bit integers")
        if kinds not in self.types:
            if self.names is None:
                self.names = FreshNames(self.program)
                self.names.taken.update(self.scope.structs, self.scope.functions)
            name = self.names.fresh("CrossGLHitTuple")
            members = [
                A.StructMemberNode(
                    f"_{i}", A.PrimitiveType("int" if kind == INT32 else "uint")
                )
                for i, kind in enumerate(kinds)
            ]
            structure = A.StructNode(name, members)
            if not kinds:
                structure.add_annotation(EMPTY_HIT_ATTRIBUTES, True)
                self.empty = self.names.fresh("crossgl_empty_hit")
                self.program.global_variables.append(
                    A.VariableNode(self.empty, A.NamedType(name), qualifiers=["static"])
                )
            self.program.structs.append(structure)
            self.types[kinds] = name
        if not kinds:
            return A.IdentifierNode(self.empty)
        return call(self.types[kinds], arguments)
