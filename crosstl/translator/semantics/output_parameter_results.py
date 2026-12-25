"""The ``out`` parameters of a vertex or fragment entry point as the structure that it returns.

rust-gpu, GLSL-style CrossGL and HLSL give a stage several outputs as parameters::

    void main(vec3 p @location(0), out vec4 position @gl_Position, out vec2 uv @location(0)) { ... }

A Mojo function has one result, and the host that calls a translated stage reads its outputs from it. The parameters
become locals, and every way out of the function returns them together::

    VertexOutputs main(vec3 p @location(0)) { vec4 position; vec2 uv; ... return VertexOutputs(position, uv); }

One ``out`` parameter of a fragment stage is left to the generator, which returns the value itself, and one structure
is returned as it is.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import FreshNames
from .rewrite import child_slot_list, clone, get_child, set_child
from .scoped_walk import program_stages

__all__ = ["return_output_parameters"]

_TARGETS = frozenset({"mojo"})
_NAMES = {"vertex": "VertexOutputs", "fragment": "FragmentOutputs"}


def _is_output(parameter):
    return "out" in (getattr(parameter, "qualifiers", None) or [])


def _return_values(node, result):
    """Give every ``return;`` below ``node`` the value that ``result()`` makes."""
    if not isinstance(node, A.ASTNode):
        return
    if isinstance(node, A.ReturnNode):
        node.value = result()
        return
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(child, A.ReturnNode):
            set_child(node, field, key, A.ReturnNode(result()))
        else:
            _return_values(child, result)


def _return(function, outputs, result, return_type):
    """Make ``outputs`` locals of ``function``, which returns ``result()`` of ``return_type``."""
    statements = function.body.statements
    _return_values(function.body, result)
    if not statements or not isinstance(statements[-1], A.ReturnNode):
        statements.append(A.ReturnNode(result()))
    statements[:0] = [
        A.VariableNode(parameter.name, clone(parameter.param_type))
        for parameter in outputs
    ]
    function.parameters = [
        parameter for parameter in function.parameters if not _is_output(parameter)
    ]
    function.return_type = return_type


def _lower(program, stage_name, function, names):
    outputs = [parameter for parameter in function.parameters if _is_output(parameter)]
    structures = {structure.name for structure in program.structs}
    held = [
        parameter
        for parameter in outputs
        if getattr(parameter.param_type, "name", None) in structures
    ]
    if held:
        if len(outputs) == 1:
            name = outputs[0].name
            _return(
                function,
                outputs,
                lambda: A.IdentifierNode(name),
                clone(outputs[0].param_type),
            )
        return
    structure = names.fresh(_NAMES[stage_name])
    program.structs.append(
        A.StructNode(
            structure,
            [
                A.StructMemberNode(
                    parameter.name,
                    clone(parameter.param_type),
                    attributes=list(parameter.attributes),
                )
                for parameter in outputs
            ],
        )
    )

    def result():
        return A.FunctionCallNode(
            A.IdentifierNode(structure),
            [A.IdentifierNode(parameter.name) for parameter in outputs],
        )

    _return(function, outputs, result, A.NamedType(structure))


def return_output_parameters(program, target) -> None:
    """Return the ``out`` parameters of the graphics entry points of ``program`` for targets with one result."""
    if str(target or "").lower() not in _TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    names = None
    for stage in program_stages(program):
        kind = getattr(stage, "stage", None)
        kind = str(getattr(kind, "value", kind) or "").lower()
        function = getattr(stage, "entry_point", None)
        if (
            kind not in _NAMES
            or not isinstance(getattr(function, "body", None), A.BlockNode)
            or getattr(function.return_type, "name", None) != "void"
        ):
            continue
        count = sum(map(_is_output, function.parameters))
        if count > 1 or (count == 1 and kind == "vertex"):
            names = names or FreshNames(program)
            _lower(program, kind, function, names)
