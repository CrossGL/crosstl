"""Common validation and tuple layout for Slang's ReportHitOptix.

Slang v2026.20 hlsl.meta.slang:21237-46 forwards a non-CUDA call as
ReportHit(tHit, hitKind, makeTuple(expand each attribs)). The binding of
the resulting tuple, including an empty one, depends on the target.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .. import ast as A
from .declaration_scopes import FreshNames
from .hub_types import INT32, UINT32, call_name
from .rewrite import (
    child_slot_list,
    get_child,
    is_pure,
    iter_subtree_nodes,
    set_child,
)
from .scoped_walk import ScopedWalker, program_stages


def intersection_stages(program):
    return (
        stage
        for stage in program_stages(program)
        if getattr(stage, "stage", None) == A.ShaderStage.RAY_INTERSECTION
    )


class OptixReports(ScopedWalker, ABC):
    """Rewrite calls in scope, with target-specific packing and refusal diagnostics."""

    infers_locals = True
    pack_empty: bool
    shadow_error: str
    arity_error: str
    type_error: str

    def __init__(self, program):
        super().__init__(program)
        self.names = None
        self.types = {}

    @abstractmethod
    def refuse(self, reason):
        """Report a target-specific diagnostic for a tuple that cannot be packed."""

    @abstractmethod
    def pack(self, report, kinds, arguments):
        """Bind a validated tuple to the target's hit attribute interface."""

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
                or self.declared("ReportHitOptix")
            ):
                continue
            replacement = self.report(child)
            if replacement is not None:
                set_child(node, field, key, replacement)

    visit_declaration = visit

    def report(self, expression):
        if self.declared("ReportHit"):
            return self.refuse(self.shadow_error)
        args = expression.arguments
        if not 2 <= len(args) <= 10:
            return self.refuse(self.arity_error)
        report = A.RayTracingOpNode(
            "ReportHit", args[:2], source_location=expression.source_location
        )
        if len(args) == 2 and not self.pack_empty:
            return report
        if any(not self.repeatable(arg) for arg in args):
            return self.refuse(
                "packing arguments with side effects could change their evaluation order"
            )
        kinds = tuple(self.scope.infer_certain(arg) for arg in args[2:])
        if any(kind not in (INT32, UINT32) for kind in kinds):
            return self.refuse(self.type_error)
        return self.pack(report, kinds, args[2:])

    def tuple_structure(self, kinds):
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
            self.program.structs.append(structure)
            self.types[kinds] = structure
        return self.types[kinds]
