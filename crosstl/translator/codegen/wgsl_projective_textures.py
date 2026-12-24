"""Projective texture lookups in WGSL, which has none, as lookups at the divided coordinate.

``textureProj(s, P)`` samples at the leading components of ``P`` divided by its last one, and the ``Offset``, ``Lod``
and ``Grad`` forms do the same (GLSL 4.60 section 8.9.2). With a 2D texture the third component of a ``vec4`` ``P`` is
ignored. ``textureCompareProj(s, P, reference)`` divides the reference as well.

A coordinate that is not a plain read is divided by a helper function, so that it is evaluated once.
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import WGSLRefusal
from ..semantics.hub_types import call_name
from ..semantics.lane_reads import parse_helper_function
from ..semantics.rewrite import child_slot_list, clone, get_child, is_pure, set_child
from ..semantics.scoped_walk import ScopedWalker

__all__ = ["divide_projective_coordinates"]

_FORMS = {
    f"{stem}Proj{form}": f"{stem}{form}"
    for stem in ("texture", "textureCompare")
    for form in ("", "Offset", "Lod", "LodOffset", "Grad", "GradOffset")
}
_COMPONENTS = "xyzw"


def _dimensions(type_node):
    """How many components address a texel of the texture type, or ``None``."""
    name = str(getattr(type_node, "name", "") or "")
    for count in (1, 2, 3):
        if f"{count}D" in name and "Array" not in name and "MS" not in name:
            return count
    return None


class _Projections(ScopedWalker):
    infers_locals = True

    def __init__(self, program):
        super().__init__(program)
        self.helpers = {}
        self.declared = {
            node.name for node in program.walk() if isinstance(node, A.FunctionNode)
        }

    def _walk(self, node):
        super()._walk(node)
        if isinstance(node, A.VariableNode):
            self.visit(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if not isinstance(child, A.FunctionCallNode):
                continue
            name = call_name(child)
            if name in _FORMS and name not in self.declared:
                set_child(node, field, key, self.divided(child, name))

    def divided(self, node, name):
        arguments = list(node.arguments or [])
        texture = self.scope.node_type(arguments[0]) if arguments else None
        count = _dimensions(texture)
        # A separate sampler stands between the texture and the coordinate.
        at = 1
        if len(arguments) > 1:
            second = self.scope.node_type(arguments[1])
            if str(getattr(second, "name", "")).lower().startswith("sampler"):
                at = 2
        coordinate = arguments[at] if len(arguments) > at else None
        value = self.scope.infer(coordinate) if coordinate is not None else None
        if count is None or value is None or not count < value.lanes <= 4:
            raise WGSLRefusal(
                f"WGSL output cannot divide the coordinate of {name}(): the type of the texture or of the "
                "coordinate is not known"
            )
        divisor = _COMPONENTS[value.lanes - 1]
        if name.startswith("textureCompare"):
            if not is_pure(coordinate) or len(arguments) <= at + 1:
                raise WGSLRefusal(
                    f"WGSL output cannot divide the coordinate and the reference of {name}(): the coordinate has "
                    "side effects"
                )
            arguments[at + 1] = A.BinaryOpNode(
                arguments[at + 1], "/", A.MemberAccessNode(clone(coordinate), divisor)
            )
        arguments[at] = self.division(coordinate, count, value.lanes, divisor)
        written = A.FunctionCallNode(A.IdentifierNode(_FORMS[name]), arguments)
        written.source_location = getattr(node, "source_location", None)
        return written

    def division(self, coordinate, count, lanes, divisor):
        leading = _COMPONENTS[:count]
        if isinstance(coordinate, (A.IdentifierNode, A.MemberAccessNode)) and is_pure(
            coordinate
        ):
            return A.BinaryOpNode(
                A.MemberAccessNode(coordinate, leading),
                "/",
                A.MemberAccessNode(clone(coordinate), divisor),
            )
        helper = f"crossgl_divide{count}_vec{lanes}"
        while helper in self.declared:
            helper += "_"
        if helper not in self.helpers:
            result = "float" if count == 1 else f"vec{count}"
            self.helpers[helper] = parse_helper_function(
                f"{result} {helper}(vec{lanes} p) {{ return p.{leading} / p.{divisor}; }}\n"
            )
        return A.FunctionCallNode(A.IdentifierNode(helper), [coordinate])


def divide_projective_coordinates(program) -> None:
    """Write the projective texture lookups of ``program`` as plain ones, in place."""
    if not isinstance(program, A.ShaderNode) or not any(
        isinstance(node, A.FunctionCallNode) and call_name(node) in _FORMS
        for node in program.walk()
    ):
        return
    projections = _Projections(program)
    projections.run_program()
    program.functions = [
        *projections.helpers.values(),
        *(getattr(program, "functions", None) or []),
    ]
