"""Entry point parameters that are clip or cull distances, as the arrays that Slang and SPIR-V have.

HLSL takes ``float2 clip : SV_ClipDistance``. slangc accepts ``float`` or ``float[]`` for that system value only
("type 'vector<float,2>' is not valid for system value semantic"), so the parameter is an array and the body works on
a local vector, which starts as the array's elements or is written to them where the entry point returns.

SPIR-V has one output array for each kind of distance. The ``out`` parameters of one kind become one array, with the
values in the order of their semantic index as DXC places them, and the body works on a local variable for each.
"""

from __future__ import annotations

import re

from .. import ast as A
from .inout_sample_masks import entry_local_names, write_at_returns

__all__ = ["pass_distance_arrays"]

_DISTANCE = re.compile(r"gl_(Clip|Cull)Distance(\d*)")


def _element(name, index):
    return A.ArrayAccessNode(
        A.IdentifierNode(name), A.LiteralNode(index, A.PrimitiveType("int"))
    )


def _pass_array(function, parameter):
    vector, local = parameter.param_type, parameter.name
    (parameter.name,) = entry_local_names(function, local, "_distances")
    parameter.param_type = A.ArrayType(A.PrimitiveType("float"), vector.size)
    elements = [_element(parameter.name, index) for index in range(vector.size)]
    qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
    start = None
    if "out" not in qualifiers:
        start = A.FunctionCallNode(A.IdentifierNode(f"vec{vector.size}"), elements)
    else:
        write_at_returns(
            function.body,
            [
                A.ExpressionStatementNode(
                    A.AssignmentNode(element, _element(local, index), "=")
                )
                for index, element in enumerate(elements)
            ],
        )
    function.body.statements.insert(0, A.VariableNode(local, vector, start))


def _attribute(parameter):
    return next(
        (
            attribute
            for attribute in parameter.attributes or []
            if _DISTANCE.fullmatch(str(attribute.name))
        ),
        None,
    )


def _join_outputs(function, kind):
    """Write the ``out`` parameters of the distances ``kind`` as one array."""
    outputs = [
        (int(match[2] or 0), parameter)
        for parameter in function.parameters
        if "out" in {str(q).lower() for q in parameter.qualifiers or []}
        and (attribute := _attribute(parameter)) is not None
        and (match := _DISTANCE.fullmatch(attribute.name))[1] == kind
    ]
    if not outputs or any(
        not isinstance(p.param_type, (A.VectorType, A.PrimitiveType))
        for _, p in outputs
    ):
        return
    (name,) = entry_local_names(function, f"{kind.lower()}_distances", "")
    written, locals_ = [], []
    for _, parameter in sorted(outputs, key=lambda output: output[0]):
        count = getattr(parameter.param_type, "size", None)
        for index in range(count or 1):
            value = A.IdentifierNode(parameter.name)
            if count:
                value = _element(parameter.name, index)
            target = _element(name, len(written))
            written.append(
                A.ExpressionStatementNode(A.AssignmentNode(target, value, "="))
            )
        locals_.append(A.VariableNode(parameter.name, parameter.param_type))
    joined = A.ParameterNode(
        name,
        A.ArrayType(A.PrimitiveType("float"), len(written)),
        qualifiers=["out"],
        attributes=[A.AttributeNode(f"gl_{kind}Distance", [])],
    )
    replaced = {id(parameter) for _, parameter in outputs}
    function.parameters = [p for p in function.parameters if id(p) not in replaced]
    function.parameters.append(joined)
    write_at_returns(function.body, written)
    function.body.statements[:0] = locals_


def pass_distance_arrays(program, target) -> None:
    """Declare the distances that ``program``'s entry points take as the arrays that ``target`` has."""
    if target not in ("slang", "vulkan"):
        return
    for stage in (getattr(program, "stages", None) or {}).values():
        function = getattr(stage, "entry_point", None)
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        if target == "vulkan":
            for kind in ("Clip", "Cull"):
                _join_outputs(function, kind)
            continue
        for parameter in list(function.parameters or []):
            if isinstance(parameter.param_type, A.VectorType) and _attribute(parameter):
                _pass_array(function, parameter)
