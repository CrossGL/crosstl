"""Matrices and arrays that an entry point exchanges as parameters, gathered into its interface structure.

HLSL and CrossGL give a stage its varyings as parameters, of any type::

    void vs(uint i : SV_VertexID, out float4 p : SV_Position, out float3x3 frame : FRAME) { ... frame[1].x = 2; ... }
    float4 fs(float3x3 frame : FRAME) : SV_Target { ... }

Metal and WGSL link scalars and vectors only. Their generators split a matrix or an array of an interface structure into
its columns or elements, but declared such a parameter whole, which Apple's compiler and WGSL refuse. For these targets
the parameters become the members of one structure, which the fragment entry takes and the vertex entry returns::

    VertexOutputs vs(uint i @gl_VertexID) { VertexOutputs outputs; ... outputs.frame[1].x = 2; ... return outputs; }
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import FreshNames
from .rewrite import child_slot_list, clone, get_child, replace_identifier, set_child
from .stage_varying_links import is_loose_varying
from .stage_varyings import semantic, stage_name, stages

__all__ = ["gather_composite_varyings"]

_TARGETS = frozenset({"metal", "wgsl"})
_OUTPUTS = frozenset({"out", "inout"})


def _directions(parameter):
    return {str(qualifier).lower() for qualifier in parameter.qualifiers or []}


def _is_composite(parameter):
    # The generators have forms of their own for the arrays of clip distances and tessellation factors.
    return isinstance(
        parameter.param_type, (A.ArrayType, A.MatrixType)
    ) and is_loose_varying(parameter)


def _member(parameter):
    return A.StructMemberNode(
        parameter.name,
        clone(parameter.param_type),
        attributes=list(parameter.attributes or []),
    )


def _gather(program, function, parameters, names, title, stem):
    """Declare a structure of ``parameters``, whose uses in ``function`` become its members; returns its name and type."""
    structure, local = names.fresh(title), names.fresh(stem)
    names.hide(function.body, *(parameter.name for parameter in parameters))
    for parameter in parameters:
        replace_identifier(
            function.body,
            parameter.name,
            A.MemberAccessNode(A.IdentifierNode(local), parameter.name),
        )
    node = A.StructNode(structure, [_member(parameter) for parameter in parameters])
    program.structs.append(node)
    return node, local


def _take(program, function, names):
    """Give ``function`` its loose inputs in one structure, when one of them is a matrix or an array."""
    loose = [
        parameter
        for parameter in function.parameters or []
        if is_loose_varying(parameter) and not _OUTPUTS & _directions(parameter)
    ]
    if not any(map(_is_composite, loose)):
        return
    node, local = _gather(program, function, loose, names, "FragmentInputs", "varyings")
    first = function.parameters.index(loose[0])
    function.parameters = [
        parameter for parameter in function.parameters if parameter not in loose
    ]
    function.parameters.insert(
        first, A.ParameterNode(local, A.NamedType(node.name), attributes=[])
    )


def _return(function, node, local):
    """Return ``local`` from ``function``, with the value it returned before in the member of that name."""
    held = None
    if getattr(function.return_type, "name", None) != "void":
        held = node.members[-1].name

    def returned(value):
        result = A.ReturnNode(A.IdentifierNode(local))
        if value is None or held is None:
            return result
        place = A.MemberAccessNode(A.IdentifierNode(local), held)
        return A.BlockNode([A.AssignmentNode(place, value), result])

    def visit(parent):
        for field, key in child_slot_list(parent):
            child = get_child(parent, field, key)
            if isinstance(child, A.ReturnNode):
                set_child(parent, field, key, returned(child.value))
            elif isinstance(child, A.ASTNode) and not isinstance(child, A.LambdaNode):
                visit(child)

    statements = function.body.statements
    ends = bool(statements) and isinstance(statements[-1], A.ReturnNode)
    visit(function.body)
    if not ends:
        statements.append(returned(None))
    statements.insert(0, A.VariableNode(local, A.NamedType(node.name)))
    function.return_type = A.NamedType(node.name)


def _give(program, function, names):
    """Return the loose outputs of ``function`` in one structure, when one of them is a matrix or an array."""
    outputs = [
        parameter
        for parameter in function.parameters or []
        if "out" in _directions(parameter)
    ]
    loose = [parameter for parameter in outputs if is_loose_varying(parameter, True)]
    if len(loose) != len(outputs) or not any(map(_is_composite, loose)):
        return
    result = function.return_type
    found = semantic(function) if getattr(result, "name", None) != "void" else None
    if found is None and getattr(result, "name", None) != "void":
        return
    node, local = _gather(program, function, outputs, names, "VertexOutputs", "outputs")
    if found is not None:
        name = names.fresh("result")
        kept = [each for each in function.attributes if each.name == found]
        node.members.append(A.StructMemberNode(name, result, attributes=kept))
        function.attributes = [
            each for each in function.attributes if each.name != found
        ]
    function.parameters = [
        parameter for parameter in function.parameters if parameter not in outputs
    ]
    _return(function, node, local)


def gather_composite_varyings(program, target) -> None:
    """Move the loose varyings of ``program`` into structures for targets that split matrices and arrays there."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    names = None
    for stage in stages(program):
        name = stage_name(stage)
        function = getattr(stage, "entry_point", None)
        if name not in ("vertex", "fragment") or not isinstance(
            getattr(function, "body", None), A.BlockNode
        ):
            continue
        if not any(map(_is_composite, function.parameters or [])):
            continue
        names = names or FreshNames(program)
        (_give if name == "vertex" else _take)(program, function, names)
