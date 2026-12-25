"""``out`` and ``inout`` entry point parameters, for targets that declare stage inputs and outputs apart.

An HLSL entry point may take ``inout float2 uv : TEXCOORD0``, which is both a stage input and a stage output of that
semantic. GLSL, SPIR-V and MSL declare the two separately, and their emitters declared only the output, so the entry
read an undefined value. :func:`split_inout_stage_parameters` gives a vertex or fragment entry point an ``in`` parameter
next to an ``out`` one, and copies the first into the second at the start of the body.

GLSL and SPIR-V declare the sample mask as an ``int`` array, and the stencil reference, layer and viewport index as
``int``, where HLSL and MSL have ``uint`` values. An entry point that writes one of them through an ``out`` parameter
gets a local of the parameter's own type instead, so its arithmetic stays as the source has it, and returns all its
outputs as a structure (:func:`return_integer_builtin_outputs`), whose members the emitters convert. MSL and WGSL get
the same structure when the entry point has ``out`` parameters and returns a structure too.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .stage_varyings import (
    GLSL_TARGETS,
    SPIRV_TARGETS,
    FreshNames,
    builtin,
    replace_statement,
    slots,
    stage_name,
    stages,
    type_name,
)

__all__ = [
    "release_unused_colour_structures",
    "return_integer_builtin_outputs",
    "split_inout_stage_parameters",
]

_TARGETS = GLSL_TARGETS | SPIRV_TARGETS | {"webgl", "metal"}
_STAGES = frozenset({"vertex", "fragment"})
# A built-in whose input and output have different names, and the name of its input.
_INPUT_BUILTINS = {"gl_SampleMask": "gl_SampleMaskIn"}
_INTEGER_OUTPUTS = frozenset(
    {"gl_SampleMask", "gl_FragStencilRefEXT", "gl_Layer", "gl_ViewportIndex"}
)
# The GLSL generator writes a parameter of these to the built-in, an ``int``, itself.
_GLSL_WRITTEN_OUTPUTS = frozenset({"gl_Layer", "gl_ViewportIndex"})
# Targets whose entry points return every output in one structure, and so have no place for an ``out`` parameter
# next to a returned structure.
_ONE_STRUCTURE_TARGETS = frozenset({"metal", "wgsl"})


def split_inout_stage_parameters(program, target):
    """Split each ``inout`` parameter of a vertex or fragment entry point when ``target`` needs it."""
    if str(target or "").lower() not in _TARGETS:
        return
    fresh = None
    for stage in stages(program):
        function = getattr(stage, "entry_point", None)
        if stage_name(stage) not in _STAGES or function is None:
            continue
        parameters, prologue = [], []
        for parameter in function.parameters or []:
            qualifiers = list(parameter.qualifiers or [])
            if "inout" not in {str(item).lower() for item in qualifiers}:
                parameters.append(parameter)
                continue
            fresh = fresh or FreshNames(program)
            received = copy.deepcopy(parameter)
            received.name = fresh(f"{parameter.name}_in")
            received.qualifiers = _with_direction(qualifiers, "in")
            for attribute in received.attributes or []:
                if attribute.name in _INPUT_BUILTINS:
                    attribute.name = _INPUT_BUILTINS[attribute.name]
            parameter.qualifiers = _with_direction(qualifiers, "out")
            parameters += [received, parameter]
            prologue.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(
                        A.IdentifierNode(parameter.name),
                        A.IdentifierNode(received.name),
                    )
                )
            )
        if prologue:
            function.parameters = parameters
            function.body.statements[:0] = prologue


def _with_direction(qualifiers, direction):
    return [direction if str(item).lower() == "inout" else item for item in qualifiers]


def return_integer_builtin_outputs(program, target):
    """Return the outputs of an entry point as one structure where ``target`` cannot take its ``out`` parameters."""
    target = str(target or "").lower()
    integers = target in GLSL_TARGETS | SPIRV_TARGETS
    if not integers and target not in _ONE_STRUCTURE_TARGETS:
        return
    fresh = None
    for stage in stages(program):
        function = getattr(stage, "entry_point", None)
        if stage_name(stage) not in _STAGES or function is None:
            continue
        outputs = [
            parameter
            for parameter in function.parameters or []
            if "out" in {str(item).lower() for item in parameter.qualifiers or []}
        ]
        if integers:
            needed = any(
                builtin(parameter) in _INTEGER_OUTPUTS
                and isinstance(parameter.param_type, A.PrimitiveType)
                and not (
                    target in GLSL_TARGETS
                    and builtin(parameter) in _GLSL_WRITTEN_OUTPUTS
                    and _computes_as_int(function, parameter)
                )
                for parameter in outputs
            )
        else:
            needed = bool(outputs) and _returned_struct(program, stage, function)
        if not needed:
            continue
        fresh = fresh or FreshNames(program)
        _return_outputs(program, stage, function, outputs, fresh)


def _computes_as_int(function, parameter):
    """Whether an ``int`` variable can stand for ``parameter``: it is an ``int`` itself, or only assigned."""
    if type_name(parameter.param_type) == "int":
        return True
    uses = assigned = 0
    for *_, node in slots(function.body):
        if isinstance(node, A.IdentifierNode) and node.name == parameter.name:
            uses += 1
        elif (
            isinstance(node, A.AssignmentNode)
            and node.operator == "="
            and isinstance(node.target, A.IdentifierNode)
            and node.target.name == parameter.name
        ):
            assigned += 1
    return uses == assigned


def _returned_struct(program, stage, function):
    returned = type_name(function.return_type)
    structs = [
        *(getattr(program, "structs", None) or []),
        *(getattr(stage, "local_structs", None) or []),
    ]
    return next((item for item in structs if item.name == returned), None)


def _return_outputs(program, stage, function, outputs, fresh):
    members, value_paths = [], []
    if function.return_type is not None and type_name(function.return_type) != "void":
        struct = _returned_struct(program, stage, function)
        if struct is not None:
            members += copy.deepcopy(list(struct.members))
            value_paths += [(member.name, member.name) for member in struct.members]
        else:
            name = fresh("returned")
            attributes = [
                attribute
                for attribute in function.attributes or []
                if str(attribute.name).lower() not in {"stage_entry", "precise"}
            ]
            function.attributes = [
                attribute
                for attribute in function.attributes or []
                if attribute not in attributes
            ]
            members.append(
                A.StructMemberNode(name, function.return_type, attributes=attributes)
            )
            value_paths.append((name, None))
    names = {member.name for member in members}
    parameter_paths = []
    for parameter in outputs:
        name = parameter.name if parameter.name not in names else fresh(parameter.name)
        names.add(name)
        parameter_paths.append((name, parameter.name))
        members.append(
            A.StructMemberNode(
                name, parameter.param_type, attributes=list(parameter.attributes or [])
            )
        )
    result = A.StructNode(fresh(f"{function.name}_outputs"), members)
    program.structs.append(result)
    source = _returned_struct(program, stage, function)
    result_type = A.NamedType(result.name)
    local, value_name = fresh("outputs"), fresh("returned_value")
    value_type, function.return_type = function.return_type, result_type

    def leave(value):
        statements = []
        if value is not None:
            statements.append(A.VariableNode(value_name, value_type, value))
        statements.append(A.VariableNode(local, A.NamedType(result.name)))
        for name, path in value_paths:
            read = A.IdentifierNode(value_name)
            statements.append(
                _store(
                    local,
                    name,
                    read if path is None else A.MemberAccessNode(read, path),
                )
            )
        for name, parameter in parameter_paths:
            statements.append(_store(local, name, A.IdentifierNode(parameter)))
        return [*statements, A.ReturnNode(A.IdentifierNode(local))]

    body = function.body
    returns = [node for *_, node in list(slots(body)) if isinstance(node, A.ReturnNode)]
    ends = bool(body.statements) and isinstance(body.statements[-1], A.ReturnNode)
    for node in returns:
        replace_statement(body, node, leave(node.value))
    if not ends and not value_paths:
        body.statements += leave(None)
    body.statements[:0] = [
        A.VariableNode(parameter.name, parameter.param_type) for parameter in outputs
    ]
    function.parameters = [
        parameter for parameter in function.parameters if parameter not in outputs
    ]
    if source is not None and not _is_stage_interface(program, source.name):
        for member in source.members:
            member.attributes = []


def release_unused_colour_structures(program, target):
    """Drop the attributes of a structure of colour outputs that no entry point returns, for Metal.

    A program may keep such a structure for its functions' own use. MSL checks the attributes of every structure, and
    ``gl_FragData`` has an MSL name only in an entry point's result.
    """
    if str(target or "").lower() != "metal":
        return
    for struct in getattr(program, "structs", None) or []:
        members = getattr(struct, "members", None) or []
        if any(
            str(attribute.name) == "gl_FragData"
            for member in members
            for attribute in getattr(member, "attributes", None) or []
        ) and not _is_stage_interface(program, struct.name):
            for member in members:
                member.attributes = []


def _is_stage_interface(program, name):
    """Whether an entry point still takes or returns the structure ``name``, directly or in another structure."""
    entries = [getattr(stage, "entry_point", None) for stage in stages(program)]
    types = [entry.return_type for entry in entries if entry is not None] + [
        parameter.param_type
        for entry in entries
        if entry is not None
        for parameter in entry.parameters or []
    ]
    structs = {struct.name: struct for struct in program.structs or []}
    pending, seen = [type_name(_element_type(item)) for item in types], set()
    while pending:
        used = pending.pop()
        if used == name:
            return True
        if used in structs and used not in seen:
            seen.add(used)
            pending += [
                type_name(_element_type(member.member_type))
                for member in structs[used].members
            ]
    return False


def _element_type(type_node):
    while isinstance(type_node, A.ArrayType):
        type_node = type_node.element_type
    return type_node


def _store(local, name, value):
    target = A.MemberAccessNode(A.IdentifierNode(local), name)
    return A.ExpressionStatementNode(A.AssignmentNode(target, value))
