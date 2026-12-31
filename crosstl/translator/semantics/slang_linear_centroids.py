"""Inputs interpolated linearly in screen space at the centroid or per sample, in Slang output.

slangc takes ``noperspective`` alone: together with ``centroid`` or ``sample`` it reports a duplicate modifier (E31202).
:func:`evaluate_linear_inputs` keeps ``noperspective`` and gives the input its value at the start of the entry point with
``EvaluateAttributeAtCentroid`` or ``EvaluateAttributeAtSample``, which interpolate as the input declares.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import iter_structs
from .stage_varyings import stage_name, stages, type_name

__all__ = ["evaluate_linear_inputs"]

_PLACES = ("centroid", "sample")


def _names(node):
    return {str(item).lower() for item in getattr(node, "qualifiers", None) or []} | {
        str(getattr(item, "name", "")).lower()
        for item in getattr(node, "attributes", None) or []
    }


def _place(node):
    names = _names(node)
    if "noperspective" not in names:
        return None
    return next((place for place in _PLACES if place in names), None)


def _drop(node, place):
    if getattr(node, "qualifiers", None):
        node.qualifiers = [q for q in node.qualifiers if str(q).lower() != place]
    if getattr(node, "attributes", None):
        node.attributes = [
            attribute
            for attribute in node.attributes
            if str(getattr(attribute, "name", "")).lower() != place
        ]


def _evaluation(access, place):
    arguments = [access()]
    if place == "sample":
        arguments.append(A.IdentifierNode("gl_SampleID"))
        function = "interpolateAtSample"
    else:
        function = "interpolateAtCentroid"
    value = A.FunctionCallNode(A.IdentifierNode(function), arguments)
    return A.ExpressionStatementNode(A.AssignmentNode(access(), value))


def evaluate_linear_inputs(program, target) -> None:
    if target != "slang" or not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    places = {
        (struct.name, member.name): _place(member)
        for struct in structs.values()
        for member in getattr(struct, "members", None) or []
        if isinstance(member, A.StructMemberNode) and _place(member) is not None
    }
    for stage in stages(program):
        if stage_name(stage) != "fragment":
            continue
        statements = []
        for parameter in getattr(stage.entry_point, "parameters", None) or []:
            name, struct = parameter.name, structs.get(type_name(parameter.param_type))
            place = _place(parameter)
            if place is not None:
                _drop(parameter, place)
                statements.append(
                    _evaluation(lambda name=name: A.IdentifierNode(name), place)
                )
            for member in getattr(struct, "members", None) or []:
                place = places.get((struct.name, member.name))
                if place is None:
                    continue
                _drop(member, place)
                statements.append(
                    _evaluation(
                        lambda name=name, member=member.name: A.MemberAccessNode(
                            A.IdentifierNode(name), member
                        ),
                        place,
                    )
                )
        if statements and isinstance(stage.entry_point.body, A.BlockNode):
            stage.entry_point.body.statements[:0] = statements
